import { useMemo } from 'react'
import { canRun, explain, fmtContext, fmtSpeed, generates, isMac, shortName, type Fit } from '../analytics/answer'
import { useCostStore } from '../analytics/costStore'
import { drawn } from '../analytics/parts'
import { deviceName } from '../analytics/plan'
import { usePlanStore } from '../analytics/planStore'
import { buildFlowScript } from '../flow/beats'
import { useFlowStore } from '../flow/flowStore'
import { useStore } from '../store'
import { HardwareSelect } from './HardwareSelect'
import { openMapSettings } from './MapSettings'

/** on phones the card is a sheet over the map: step aside */
const showMap = () => window.dispatchEvent(new Event('mm:sheet-close'))

/** Top of the panel (design doc §31): the two questions people arrive with,
 *  answered in words before any number. Everything finer is one click away. */
export function AnswerCard() {
  const doc = useStore((s) => s.doc)
  const index = useStore((s) => s.index)
  const report = useCostStore((s) => s.report)
  const lens = useCostStore((s) => s.lens)
  const weights = useCostStore((s) => s.assumptions.weights ?? 'stored')
  const setLens = useCostStore((s) => s.setLens)
  const setA = useCostStore((s) => s.setAssumptions)
  const { gpuName: preset, mem, headroom } = usePlanStore((s) => s.s)
  const gpuName = deviceName(preset, mem)
  const chosen = usePlanStore((s) => s.chosen)
  const upd = usePlanStore((s) => s.upd)
  const expanded = useStore((s) => s.expanded)
  const flowing = useFlowStore((s) => s.active)
  const activate = useFlowStore((s) => s.activate)

  const story = useMemo(() => (doc && index && report ? explain(doc, index, report) : []), [doc, index, report])
  const a = useMemo(() => (doc && index ? canRun(doc, index, { name: gpuName, mem, headroom }) : null), [doc, index, gpuName, mem, headroom])
  const seconds = useMemo(() => (doc && index ? Math.floor(buildFlowScript(doc, index, expanded).total) : 0), [doc, index, expanded])
  if (!doc || !a) return null

  const hw = shortName(gpuName)
  const asIs = doc.variant ? `as ${doc.variant}` : 'as published'
  const at = (w: string) => (w === 'stored' ? asIs : `at ${w}`)
  const open = (f?: Fit) => {
    if (f) {
      setA({ weights: f.weights })
      if (f.count > 1) upd({ tp: f.count, pp: 1 })
    }
    openMapSettings()
    showMap()
  }
  const onMap = (f: Fit) => lens === 'vram' && weights === f.weights
  const context = a.one && generates(doc) ? fmtContext(a.one.plan) : null
  const extras = [context && `Room for ${context}`, a.tokensPerSec != null && fmtSpeed(a.tokensPerSec)].filter(Boolean)
  const canLink = doc.weights_format !== 'gguf' && /^[\w.-]+\/[\w.-]+$/.test(doc.model_id)
  const quantized = [a.one, ...a.many, a.biggerMac].some((f) => f != null && f.weights !== 'stored')

  return (
    <section className="mm-answer" aria-label="How it works, and can I run it">
      <h3>how it works</h3>
      {story.map((s) => <p key={s}>{s}</p>)}
      {doc.trace.length > 0 && !flowing && (
        <button className="mm-btn mm-answer-watch" onClick={() => { activate(); showMap() }}>
          ▶ watch it run{seconds > 0 ? ` · ${seconds} s` : ''}
        </button>
      )}

      <h3>can I run it?</h3>
      <label className="mm-answer-hw">on
        <HardwareSelect label="My hardware" />
      </label>
      <div className="mm-answer-verdict" aria-live="polite">
        {!chosen && <p>It takes about {a.needs.map((n) => `${n.gb} GB ${at(n.weights)}`).join(', or ')}.</p>}
        {chosen && a.one?.weights === 'stored' && <p className="is-ok">✓ Fits {asIs}</p>}
        {chosen && a.one?.weights !== 'stored' && (
          <p className="is-over">✗ Too big {a.one || a.needs.length === 1 ? asIs : `even at ${a.needs[1].weights}`}{' '}
            <span className="mm-dim">(takes {a.needs[a.one ? 0 : a.needs.length - 1].gb} GB, {hw} has {mem}{isMac(gpuName) ? ' for models' : ''})</span>
          </p>
        )}
        {chosen && a.turns && (
          <p className="is-ok">✓ Fits {at(a.turns.weights)} if its parts take turns{' '}
            <span className="mm-dim">(CPU offload, slower: the biggest, {a.turns.part}, takes {a.turns.gb} GB)</span>
          </p>
        )}
        {chosen && a.one && a.one.weights !== 'stored' && <p className="is-ok">✓ Fits at {a.one.weights}</p>}
        {chosen && extras.length > 0 && <p className="mm-answer-extra">{extras.join(' · ')}</p>}
        {chosen && a.one && a.one.weights !== 'stored' && !onMap(a.one) && (
          <button className="mm-btn mm-answer-switch" onClick={() => open(a.one!)}>switch to {a.one.weights}</button>
        )}
        {chosen && a.many.map((f) => (
          <p key={f.weights} className="is-multi">
            {f.count}× {hw} would do it {at(f.weights)}{' '}
            {!onMap(f) && <button className="mm-link" onClick={() => open(f)}>show</button>}
          </p>
        ))}
        {chosen && a.biggerMac && <p className="is-multi">The smallest that would do it: {a.biggerMac.name} {at(a.biggerMac.weights)}</p>}
        {chosen && !a.one && !a.many.length && !a.biggerMac && !a.turns && <p>{isMac(gpuName) ? 'No Mac is big enough.' : drawn(doc) ? 'It needs a card with more memory.' : `Not on 16× ${hw} either.`}</p>}
        {chosen && quantized && canLink && (
          <p><a href={`https://huggingface.co/models?other=base_model:quantized:${doc.model_id}`} target="_blank" rel="noreferrer">quantized versions on Hugging Face ↗</a></p>
        )}
      </div>
      <p className="mm-answer-foot">
        {drawn(doc) ? 'estimate, counting the weights; the picture itself takes a few GB more, the larger the more' : a.weightsOnly ? 'estimate, counting the weights only' : generates(doc) ? `estimate for one ${a.T.toLocaleString('en-US')}-token chat` : 'estimate'}
        {' · '}
        <button className="mm-link" onClick={() => (lens !== 'none' ? setLens('none') : open())}>{lens !== 'none' ? 'hide settings' : 'more settings'}</button>
      </p>
    </section>
  )
}
