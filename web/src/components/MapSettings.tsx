import { useMemo, useState } from 'react'
import { isMac, quantizedFit, shortName } from '../analytics/answer'
import { fmtBytes, fmtInt, fmtMacs, LENSES, lensesFor, type Lens } from '../analytics/cost'
import { DTYPE_OPTIONS, useCostStore, WEIGHT_OPTIONS } from '../analytics/costStore'
import { drawn } from '../analytics/parts'
import { deviceName, modelContext, planServing, type Plan, type PlanRequest } from '../analytics/plan'
import { usePlanStore } from '../analytics/planStore'
import { fmtParams } from '../fmt'
import { useStore } from '../store'
import { HardwareSelect } from './HardwareSelect'
import { Planner } from './Planner'

const T_SERVE = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
const T_ANY = [1, 8, 32, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]

/** Open the settings on "can I run it?", and frame the graph below them —
 *  unless a module is selected: then the view is where the visitor put it. */
export function openMapSettings() {
  useCostStore.getState().setLens('vram')
  if (useStore.getState().selected == null) setTimeout(() => window.dispatchEvent(new Event('mm:refit')), 60)
}

/** "More settings" (design doc §26, §32): one strip on the map that holds every
 *  knob behind the numbers. What it colors the map by decides which knobs
 *  show; for "memory to run it" that is the fit verdict, with GPU counts and
 *  fine-tuning one step further in. */
export function MapSettings({ embed }: { embed?: boolean }) {
  const lens = useCostStore((s) => s.lens)
  const a = useCostStore((s) => s.assumptions)
  const setA = useCostStore((s) => s.setAssumptions)
  const setLens = useCostStore((s) => s.setLens)
  const [more, setMore] = useState(false)
  const doc = useStore((s) => s.doc)
  const gen = doc != null && drawn(doc)
  const running = lens === 'vram'
  const stops = running ? T_SERVE : T_ANY
  const tIdx = Math.max(0, stops.findIndex((t) => t >= a.T))

  return (
    <div className="mm-vrambar" role="region" aria-label="Map settings">
      <div className="mm-vram-knobs">
        {!embed && (
          <label>color by
            <select value={lens} onChange={(e) => setLens(e.target.value as Lens)} aria-label="color the map by">
              {lensesFor(doc).map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
            </select>
          </label>
        )}
        {lens !== 'params' && !gen && (
          <>
            <label className="mm-vram-ctx">context <b>{fmtInt(a.T)}</b>
              <input type="range" min={0} max={stops.length - 1} step={1} value={tIdx}
                onChange={(e) => setA({ T: stops[Number(e.target.value)] })} aria-label="context length" />
            </label>
            <label>batch
              <input type="number" min={1} max={4096} value={a.B} onChange={(e) => setA({ B: Math.max(1, Number(e.target.value) || 1) })} aria-label="batch" />
            </label>
          </>
        )}
        {(lens === 'memory' || lens === 'kv') && (
          <label>stored as
            <select value={a.dtypeLabel} onChange={(e) => setA({ dtypeLabel: e.target.value })} aria-label="activation precision">
              {DTYPE_OPTIONS.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
        )}
        {running && (
          <>
            <label>weights
              <select value={a.weights ?? 'stored'} onChange={(e) => setA({ weights: e.target.value })} aria-label="weight precision">
                {WEIGHT_OPTIONS.map((w) => <option key={w} value={w}>{w === 'stored' ? 'as stored' : w === 'f8' ? 'fp8' : w}</option>)}
              </select>
            </label>
            <label>on <HardwareSelect label="GPU" /></label>
          </>
        )}
        {!embed && <button className="mm-vram-close" onClick={() => setLens('none')} aria-label="Close settings" title="Close, and color the map by kind again">×</button>}
      </div>
      {running ? <Verdict more={more} setMore={setMore} /> : <Readout />}
      {running && more && !gen && <Planner onClose={() => setMore(false)} />}
    </div>
  )
}

/** The number behind the colors, for the lenses that are not about fitting. */
function Readout() {
  const lens = useCostStore((s) => s.lens)
  const report = useCostStore((s) => s.report)
  const a = useCostStore((s) => s.assumptions)
  if (!report) return null
  const r = report.root
  const tokens = Math.max(1, a.T * a.B)
  const value =
    lens === 'params' ? `${fmtParams(useStore.getState().doc?.params_total ?? 0)} parameters`
      : lens === 'compute' ? `${fmtMacs(r.macs / tokens)} per token`
        : lens === 'memory' ? `${fmtBytes(r.actBytes)} of activations`
          : r.kvPerToken ? `${fmtBytes(r.kvPerToken * tokens)} KV cache` : 'no KV cache'
  return (
    <p className="mm-vram-readout"><b>{value}</b> <span className="mm-dim">· {LENSES.find((l) => l.id === lens)?.hint}</span></p>
  )
}

/** Weights + KV + activations stacked against one device, and what it takes
 *  when one is not enough. */
function Verdict({ more, setMore }: { more: boolean; setMore: (v: boolean) => void }) {
  const doc = useStore((s) => s.doc)
  const index = useStore((s) => s.index)
  const a = useCostStore((s) => s.assumptions)
  const setA = useCostStore((s) => s.setAssumptions)
  const s = usePlanStore((st) => st.s)
  const chosen = usePlanStore((st) => st.chosen)
  const device = deviceName(s.gpuName, s.mem)
  const mac = isMac(device)

  const fit = useMemo(() => {
    if (!doc || !index) return null
    const base: PlanRequest = {
      gpus: 1, gpuMemoryGb: s.mem, tp: 1, pp: 1, T: a.T, B: a.B, dtypeLabel: a.dtypeLabel, bytes: a.bytes,
      weights: a.weights, weightBytes: a.weightBytes, headroom: s.headroom,
    }
    const one = planServing(doc, index, base)
    // the smallest tensor-parallel group this GPU needs (same ladder as the planner's tp menu)
    let needs: { tp: number; plan: Plan } | null = one.fits ? { tp: 1, plan: one } : null
    if (!needs && !mac && !drawn(doc)) {
      for (const tp of [2, 4, 8, 16]) {
        const p = planServing(doc, index, { ...base, gpus: tp, tp })
        if (p.fits) { needs = { tp, plan: p }; break }
      }
    }
    const smaller = one.fits ? null : quantizedFit(doc, index, { name: device, mem: s.mem, headroom: s.headroom }, a)
    return { one, needs, smaller }
  }, [doc, index, a, device, mac, s.mem, s.headroom])
  if (!doc || !fit) return null

  const st = fit.one.stages[0]
  const cap = fit.one.perGpuCapacityBytes
  const total = st.totalBytesPerGpu
  const pct = (b: number) => (cap > 0 ? Math.min(100, (b / cap) * 100) : 0)
  const gpuShort = shortName(device)
  const kvWins = st.kvBytesPerGpu > st.weightBytesPerGpu
  const gen = drawn(doc)
  const limit = gen ? null : modelContext(doc)

  return (
    <div className="mm-vram-verdict">
      {chosen && (
        <div className={`mm-vram-bar ${total > cap ? 'is-over' : ''}`} title={`${Math.round(pct(total))}% of ${fmtBytes(cap)} usable`}>
          <i className="w" style={{ width: `${pct(st.weightBytesPerGpu)}%` }} title={`weights ${fmtBytes(st.weightBytesPerGpu)}`} />
          <i className="k" style={{ width: `${pct(st.kvBytesPerGpu)}%` }} title={`KV cache ${fmtBytes(st.kvBytesPerGpu)}`} />
          <i className="a" style={{ width: `${pct(st.actBytesPerGpu)}%` }} title={`activations ${fmtBytes(st.actBytesPerGpu)}`} />
        </div>
      )}
      <span className="mm-vram-legend">
        <i className="w" /> weights {fmtBytes(st.weightBytesPerGpu)}
        {!gen && <><i className="k" /> KV {fmtBytes(st.kvBytesPerGpu)}{kvWins && <em> — the cache outweighs the model</em>}
        <i className="a" /> act {fmtBytes(st.actBytesPerGpu)}</>}
        <span className="mm-dim"> = {fmtBytes(total)}{chosen ? ` of ${fmtBytes(cap)}` : ''}</span>
      </span>
      {!chosen && <span className="mm-vram-fit is-multi">takes about {Math.ceil(total / (1 - s.headroom) / 2 ** 30)} GB</span>}
      {chosen && (
        <span className={`mm-vram-fit ${fit.needs ? (fit.needs.tp === 1 ? 'is-ok' : 'is-multi') : 'is-over'}`}>
          {fit.needs
            ? fit.needs.tp === 1
              ? <>fits on {mac ? '' : '1× '}{gpuShort}{fit.one.maxContextTokens ? <span className="mm-dim"> · up to {fmtInt(fit.one.maxContextTokens)} tokens{fit.one.maxContextTokens < fit.one.memoryContextTokens ? ', the model’s limit' : ''}</span> : null}</>
              : <>needs {fit.needs.tp}× {gpuShort} <span className="mm-dim">(tensor-parallel)</span></>
            : <>does not fit on {mac || gen ? '' : '16× '}{gpuShort}{gen && !mac ? ' all at once' : ''}</>}
        </span>
      )}
      {chosen && fit.smaller && (
        <button className="mm-btn mm-vram-switch" onClick={() => setA({ weights: fit.smaller!.weights })}>
          fits {mac ? '' : 'on one '}at {fit.smaller.weights} — switch
        </button>
      )}
      {limit != null && a.T > limit && <span className="mm-vram-past">longer than the {fmtInt(limit)} tokens this model was made for</span>}
      {!gen && (
        <button className={`mm-btn mm-vram-more ${more ? 'is-on' : ''}`} onClick={() => setMore(!more)} aria-expanded={more}>
          GPUs &amp; fine-tuning {more ? '▴' : '▾'}
        </button>
      )}
    </div>
  )
}
