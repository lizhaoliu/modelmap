import { useMemo } from 'react'
import { leafName } from '../fmt'
import type { FlowScript } from '../flow/beats'
import { caption } from '../flow/captions'
import type { FlowApi } from '../flow/engine'
import { useFlowStore } from '../flow/flowStore'
import { buildMicro } from '../flow/micro'
import { useStore } from '../store'
import { MicroView } from './MicroView'
import { Shape } from './Shape'

const SPEEDS = [0.5, 1, 2, 4]

function fmtTime(s: number): string {
  const m = Math.floor(s / 60)
  return `${m}:${Math.floor(s % 60).toString().padStart(2, '0')}`
}

export function FlowBar({ script, api }: { script: FlowScript; api: FlowApi }) {
  const active = useFlowStore((s) => s.active)
  const playing = useFlowStore((s) => s.playing)
  const speed = useFlowStore((s) => s.speed)
  const beatIdx = useFlowStore((s) => s.beatIdx)
  const tCoarse = useFlowStore((s) => s.tCoarse)
  const total = useFlowStore((s) => s.total)
  const play = useFlowStore((s) => s.play)
  const pause = useFlowStore((s) => s.pause)
  const setSpeed = useFlowStore((s) => s.setSpeed)
  const detail = useFlowStore((s) => s.detail)
  const setDetail = useFlowStore((s) => s.setDetail)
  const deactivate = useFlowStore((s) => s.deactivate)
  const doc = useStore((s) => s.doc)
  const index = useStore((s) => s.index)

  const at = Math.min(beatIdx, script.beats.length - 1)
  const now = script.beats[at]
  // while it plays, what is said at a stop stands until the next one; paused
  // on a part in between, the part gets its own words
  let said = at
  if (playing) while (said > 0 && script.beats[said].passing) said--
  const beat = script.beats[said]?.passing ? now : script.beats[said]
  const node = beat && index ? index.byId.get(beat.node) : undefined
  const micro = useMemo(
    () => (detail && node && doc && index && beat && !beat.again ? buildMicro(node, doc, index, beat) : null),
    [detail, node, doc, index, beat],
  )

  if (!active || !doc || !index || !script.beats.length || !beat || !now) return null
  const inShape = beat.inShapes[0]
  const outShape = beat.outShapes[0]

  return (
    <div className="mm-flowbar-wrap">
      {micro && (
        <MicroView key={said} script={micro} beatDur={beat.dur} elapsed={Math.max(0, tCoarse - beat.start)} />
      )}
      <div className="mm-hud">
        <span className="mm-hud-name">{leafName(beat.node)}</span>
        {now.member && (
          <span className="mm-hud-member">
            layer {now.member.ordinal} / {now.member.count}
          </span>
        )}
        {node && <span className="mm-hud-caption">{caption(node, doc, index, beat) ?? node.cls}</span>}
        {detail && (
          <span className="mm-hud-shapes">
            {inShape ? <Shape shape={inShape} labels={index.dimLabels} batch={index.traceBatch} /> : '—'}{' '}
            <span className="mm-hud-arrow">→</span>{' '}
            {outShape ? <Shape shape={outShape} labels={index.dimLabels} batch={index.traceBatch} /> : '—'}
          </span>
        )}
      </div>
      <div className="mm-flowbar">
        <button
          className="mm-flow-play"
          onClick={() => (playing ? pause() : play())}
          title="Play / pause (Space)"
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? '❚❚' : '▶'}
        </button>
        <input
          type="range"
          className="mm-flow-scrub"
          min={0}
          max={total}
          step={0.01}
          value={Math.min(tCoarse, total)}
          onChange={(e) => api.seek(Number(e.target.value))}
          aria-label="Replay position"
        />
        <span className="mm-flow-time">
          {fmtTime(tCoarse)} / {fmtTime(total)}
        </span>
        {doc.fidelity === 'structural' && (
          <span className="mm-flow-approx" title={doc.notes.join('\n')}>
            approximate order
          </span>
        )}
        <button
          className="mm-btn"
          onClick={() => setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length])}
          title="Playback speed"
        >
          {speed}×
        </button>
        <button
          className={`mm-btn mm-flow-detail ${detail ? 'is-on' : ''}`}
          onClick={() => setDetail(!detail)}
          aria-pressed={detail}
          title="Tensor shapes, and the steps inside each part"
        >
          details
        </button>
        <button className="mm-btn" onClick={deactivate} title="Exit flow mode (Esc)">
          ✕
        </button>
      </div>
    </div>
  )
}
