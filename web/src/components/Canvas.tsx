import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  ViewportPortal,
  useReactFlow,
  type Edge,
} from '@xyflow/react'
import { useCostStore } from '../analytics/costStore'
import { buildFlowScript } from '../flow/beats'
import { useFlowEngine } from '../flow/engine'
import { useFlowStore } from '../flow/flowStore'
import { useLiveStore } from '../live/liveStore'
import { isPortrait, layoutGraph, type MMNode, type Rect } from '../graph/layout'
import { edgeTypes } from '../graph/edges'
import { nodeTypes } from '../graph/nodes'
import { useViewStore } from '../graph/viewStore'
import { useStore } from '../store'
import type { Kind } from '../types'
import { useIsMobile } from '../useMobile'
import { Breadcrumb } from './Breadcrumb'
import { MapSettings } from './MapSettings'
import { NodeFinder } from './NodeFinder'
import { FlowBar } from './FlowBar'

const KIND_HEX: Record<Kind, string> = {
  embedding: '#4E63C8',
  head: '#4E63C8',
  attention: '#C6537E',
  mlp: '#2E8F84',
  moe: '#2E8F84',
  norm: '#8593A6',
  linear: '#7C8798',
  conv: '#7C8798',
  container: '#AAB4C2',
  module: '#AAB4C2',
}

interface View {
  nodes: MMNode[]
  edges: Edge[]
  positions: Record<string, Rect>
}

/** Keeps several canvases' viewports in lockstep (compare mode). */
export class LinkGroup {
  private setters = new Map<string, (v: { x: number; y: number; zoom: number }) => void>()
  private busy = false
  register(id: string, set: (v: { x: number; y: number; zoom: number }) => void): () => void {
    this.setters.set(id, set)
    return () => {
      this.setters.delete(id)
    }
  }
  broadcast(from: string, v: { x: number; y: number; zoom: number }) {
    if (this.busy) return
    this.busy = true
    try {
      for (const [id, set] of this.setters) if (id !== from) set(v)
    } finally {
      this.busy = false
    }
  }
}

/** below this zoom the names on the map can't be read: better to follow the pulse */
const READABLE = 0.5
/** how much of the canvas, from the top, the replay's captions (or a parts list's note) leave free */
const clearOf = (el: HTMLElement | null) => el?.querySelector<HTMLElement>('.mm-flowbar-wrap, .mm-partslist')?.offsetTop ?? el?.offsetHeight ?? 0

export function Canvas({
  link,
  flowEnabled = true,
  costs = true,
  primary = true,
}: {
  link?: { group: LinkGroup; id: string }
  flowEnabled?: boolean
  costs?: boolean
  /** the main /m/{id} canvas publishes its view for the export menu */
  primary?: boolean
} = {}) {
  const doc = useStore((s) => s.doc)
  const index = useStore((s) => s.index)
  const expanded = useStore((s) => s.expanded)
  const selected = useStore((s) => s.selected)
  const select = useStore((s) => s.select)
  const expand = useStore((s) => s.expand)
  const collapse = useStore((s) => s.collapse)
  const lastExpanded = useStore((s) => s.lastExpanded)
  const clearLastExpanded = useStore((s) => s.clearLastExpanded)
  const { fitView, fitBounds, setViewport } = useReactFlow()
  const pad = 0.12
  useEffect(() => (link ? link.group.register(link.id, (v) => setViewport(v)) : undefined), [link, setViewport])
  const wrapRef = useRef<HTMLDivElement | null>(null)
  /** the whole graph in view — below the settings strip and above the replay's
   *  captions, not under them */
  const frame = useCallback((duration?: number) => {
    const el = wrapRef.current
    const H = el?.offsetHeight ?? 0
    const strip = el?.querySelector<HTMLElement>('.mm-vrambar')
    const below = strip ? strip.offsetTop + strip.offsetHeight + 14 : 0
    const corner = el?.querySelector('.mm-partslist') && el.querySelector('.mm-minimap')
    const above = corner ? corner.getBoundingClientRect().top - el!.getBoundingClientRect().top : clearOf(el)
    // a strip opened up to its planner leaves too little to frame anything in
    const room = below > 0 && H - below > 200
    void fitView({ padding: room || above < H ? { x: above < H ? 0.06 : pad, top: room ? `${below}px` : 0.06, bottom: above < H ? `${H - above + 14}px` : pad } : pad, duration })
  }, [fitView, pad])

  const recompute = useCostStore((s) => s.recompute)
  const lens = useCostStore((s) => s.lens)
  const embed = new URL(location.href).searchParams.get('embed') === '1'
  useEffect(() => { if (costs) recompute(doc, index) }, [doc, index, recompute, costs])
  const [view, setView] = useState<View>({ nodes: [], edges: [], positions: {} })
  const lastModel = useRef<string | null>(null)
  const mobile = useIsMobile()
  const pulseRef = useRef<HTMLDivElement | null>(null)

  // the layout follows the canvas's own shape (not the window's: a compare
  // pane is tall inside a wide window). null until the canvas is measured —
  // laying out before that would draw one orientation and then flip.
  const [portrait, setPortrait] = useState<boolean | null>(null)
  const lastPortrait = useRef<boolean | null>(null)
  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const measure = () => setPortrait((cur) => isPortrait(el.clientWidth, el.clientHeight, cur ?? false))
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const flowActive = useFlowStore((s) => s.active)
  const script = useMemo(
    () => (doc && index ? buildFlowScript(doc, index, expanded) : { beats: [], total: 0 }),
    [doc, index, expanded],
  )
  const api = useFlowEngine(script, view.positions, pulseRef)

  // ---- §19/§33 the replay's camera: the whole map in view above the captions
  // if it can be read at that size, and then the camera stays put. Otherwise it
  // moves, once per stop, and only for one that is out of sight or behind the
  // captions; a manual pan/zoom hands it over, until play is pressed again.
  const follow = useFlowStore((s) => s.follow)
  const detail = useFlowStore((s) => s.detail)
  const beat = useFlowStore((s) => (s.active ? script.beats[s.beatIdx] : undefined))
  const stop = beat && !beat.passing ? beat.node : null
  const starting = beat != null && beat === script.beats[0]
  const { getViewport, setCenter } = useReactFlow()
  const laidOut = view.nodes.length > 0
  const boxes = useRef(view.positions)
  useEffect(() => { boxes.current = view.positions }, [view.positions])
  /** frame the whole map, unless its names would be too small to read */
  const frameReadably = useCallback((duration: number) => {
    const el = wrapRef.current
    const all = Object.values(boxes.current)
    if (!el || !all.length) return false
    const w = Math.max(...all.map((r) => r.x + r.w)) - Math.min(...all.map((r) => r.x))
    const h = Math.max(...all.map((r) => r.y + r.h)) - Math.min(...all.map((r) => r.y))
    if (Math.min(el.clientWidth / w, clearOf(el) / h) * 0.88 < READABLE) return false
    frame(duration)
    return true
  }, [frame])
  const [resized, setResized] = useState(0)
  useEffect(() => {
    const on = () => {
      const flow = useFlowStore.getState()
      if (!flow.active || !flowEnabled) return frame(200)
      if (flow.follow && !frameReadably(200)) setResized((n) => n + 1) // take aim again
    }
    window.addEventListener('mm:refit', on)
    return () => window.removeEventListener('mm:refit', on)
  }, [frame, frameReadably, flowEnabled])
  useEffect(() => {
    if (!flowActive || !flowEnabled || !laidOut) return
    const t = setTimeout(() => { if (useFlowStore.getState().follow) frameReadably(350) }, 40)
    return () => clearTimeout(t)
  }, [flowActive, flowEnabled, laidOut, detail, frameReadably])
  useEffect(() => {
    if (!flowActive || !flowEnabled || !follow || stop == null) return
    // after the captions of this stop are laid out, and any refit has eased in
    const t = setTimeout(() => {
      const el = wrapRef.current
      const r = view.positions[stop]
      if (!el || !r) return
      const vp = getViewport()
      const W = el.clientWidth
      const H = clearOf(el)
      const left = r.x * vp.zoom + vp.x
      const top = r.y * vp.zoom + vp.y
      const right = left + r.w * vp.zoom
      const bottom = top + r.h * vp.zoom
      const readable = vp.zoom > READABLE - 0.01
      if (readable && left >= 0 && right <= W && top >= 0 && bottom <= H) return
      const zoom = Math.max(vp.zoom, READABLE)
      const fits = r.w * zoom < W && r.h * zoom < H
      if (!fits) {
        // a whole opened stack: step back if that can be read, else stay while it
        // fills the view, else go to its top, where its name and count are
        if (frameReadably(380)) return
        if (readable && right > 0 && left < W && Math.min(bottom, H) - Math.max(top, 0) > H / 2) return
      }
      // setCenter aims at the middle of the canvas; the free part's is higher
      void setCenter(r.x + r.w / 2, r.y + (fits ? r.h / 2 : H / 2 / zoom) + (el.clientHeight - H) / 2 / zoom, { zoom, duration: 380 })
    }, starting ? 450 : 30)
    return () => clearTimeout(t)
  }, [flowActive, flowEnabled, follow, detail, stop, starting, resized, view.positions, getViewport, setCenter, frameReadably])

  // ---- §19 first-visit autoplay: the animation should not hide behind a
  // button. Once per browser, a loaded model starts its replay by itself
  // (never under reduced motion, never in compare/embed canvases).
  const setToast = useStore((s) => s.setToast)
  const autoTried = useRef(false)
  useEffect(() => {
    if (!primary || !flowEnabled || !doc?.trace.length || autoTried.current) return
    if (!view.nodes.length) return
    if (useFlowStore.getState().active) return
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
    if (localStorage.getItem('mm-autoflow-done')) return
    autoTried.current = true
    localStorage.setItem('mm-autoflow-done', '1')
    const t = setTimeout(() => {
      useFlowStore.getState().activate({ auto: true })
      setToast('Replaying the forward pass — Esc exits, F replays')
    }, 900)
    return () => clearTimeout(t)
  }, [primary, flowEnabled, doc, view.nodes.length, setToast])

  // §20 live generation ripple: each sampled token sweeps the visible
  // top-of-graph chain left to right — the map breathes with the model
  const genCount = useLiveStore((s) => s.genCount)
  useEffect(() => {
    if (!primary || genCount === 0) return
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const tops = view.nodes
      .filter((n) => !n.parentId || (n.parentId && !view.nodes.find((m) => m.id === n.parentId)?.parentId))
      .filter((n) => view.positions[n.id])
      .sort((a, b) =>
        portrait ? view.positions[a.id].y - view.positions[b.id].y : view.positions[a.id].x - view.positions[b.id].x,
      )
      .slice(0, 14)
    const timers = tops.map((n, i) =>
      setTimeout(() => {
        const el = document.querySelector(`.react-flow__node[data-id="${CSS.escape(n.id)}"]`)
        el?.classList.add('mm-live-tick')
        setTimeout(() => el?.classList.remove('mm-live-tick'), 260)
      }, i * 45),
    )
    return () => timers.forEach(clearTimeout)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [genCount, primary])

  // an autoplay that reaches the end bows out by itself
  const playing = useFlowStore((s) => s.playing)
  useEffect(() => {
    const f = useFlowStore.getState()
    if (!f.active || !f.auto || playing || f.tCoarse < f.total - 1e-3 || f.total === 0) return
    const t = setTimeout(() => {
      const g = useFlowStore.getState()
      if (g.active && g.auto && !g.playing) {
        g.deactivate()
        setToast('That was one forward pass — press F or ▶ flow to replay')
      }
    }, 1600)
    return () => clearTimeout(t)
  }, [playing, setToast])

  useEffect(() => {
    if (!doc || !index || portrait === null) return
    let alive = true
    layoutGraph(doc, index, expanded, { portrait }).then((v) => {
      if (!alive) return
      setView(v)
      if (primary) useViewStore.getState().set(v)
      const turned = lastPortrait.current !== null && lastPortrait.current !== portrait
      lastPortrait.current = portrait
      if (lastModel.current !== doc.model_id || turned) {
        // a new model, or the same one re-laid for a canvas that changed
        // shape (rotated phone, resized window): frame the whole map again
        lastModel.current = doc.model_id
        requestAnimationFrame(() => frame())
      } else if (lastExpanded && v.positions[lastExpanded]) {
        // frame the container that just opened so its extent is unmistakable
        const r = v.positions[lastExpanded]
        requestAnimationFrame(() => {
          fitBounds({ x: r.x, y: r.y, width: r.w, height: r.h }, { padding: pad + 0.1, duration: 350 })
          clearLastExpanded()
        })
      }
    })
    return () => {
      alive = false
    }
  }, [doc, index, expanded, portrait, frame, fitBounds, lastExpanded, clearLastExpanded, pad, primary])

  const nodes = useMemo(() => {
    // ancestors of the selection get a strengthened border — the trail
    // that pairs with the breadcrumb
    const ancestors = new Set<string>()
    if (selected) {
      const parts = selected.split('.')
      for (let i = 1; i < parts.length; i++) ancestors.add(parts.slice(0, i).join('.'))
    }
    return view.nodes.map((n) => ({
      ...n,
      selected: n.id === selected,
      className: ancestors.has(n.id) ? 'mm-ancestor' : undefined,
    }))
  }, [view.nodes, selected])

  // keyboard: E expand · C collapse · 0 fit · F flow · Space play/pause ·
  // ←/→ step beats · Esc exit flow / deselect (design doc §07–08)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLInputElement
      const isRange = t.tagName === 'INPUT' && t.type === 'range'
      const isText = (t.tagName === 'INPUT' && !isRange) || t.tagName === 'TEXTAREA'
      if (isText || e.metaKey || e.ctrlKey) return
      // a focused scrubber keeps native ←/→ fine-stepping
      if (isRange && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) return
      const flow = useFlowStore.getState()
      if (e.key === 'Escape') {
        if (flow.active) flow.deactivate()
        else select(null)
      } else if (e.key === '0') frame(250)
      else if (e.key === 'f' && flowEnabled && doc?.trace.length) {
        flow.active ? flow.deactivate() : flow.activate()
      } else if (e.key === ' ' && flow.active) {
        e.preventDefault()
        flow.playing ? flow.pause() : flow.play()
      } else if (e.key === 'ArrowRight' && flow.active) api.stepBeat(1)
      else if (e.key === 'ArrowLeft' && flow.active) api.stepBeat(-1)
      else if (e.key === 'e' && selected) expand(selected)
      else if (e.key === 'c' && selected) collapse(selected)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selected, select, expand, collapse, frame, doc, api, flowEnabled])

  return (
    <div className={`mm-canvas ${flowActive && flowEnabled ? 'mm-flow-on' : ''}`} ref={wrapRef}>
      <ReactFlow
        nodes={nodes}
        edges={view.edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodeClick={(_, n) => select(n.id)}
        onPaneClick={() => select(null)}
        onMove={(event, v) => {
          if (link) link.group.broadcast(link.id, v)
          // a real user gesture during flow takes the camera back
          if (event && useFlowStore.getState().active && useFlowStore.getState().follow) {
            useFlowStore.getState().setFollow(false)
          }
        }}
        minZoom={0.08}
        maxZoom={2.5}
        // d3-zoom's dblclick handler stops propagation before React sees it,
        // which silently killed double-click-to-open on every node; double-click
        // means "open" here, never "zoom"
        zoomOnDoubleClick={false}
        fitView
        proOptions={{ hideAttribution: false }}
        nodesConnectable={false}
        nodesDraggable={false}
        elementsSelectable
      >
        <Background variant={BackgroundVariant.Dots} gap={26} size={1.2} className="mm-bg" />
        {/* a tall pane (compare side, narrow window) has no corner to spare for a minimap */}
        {!mobile && !portrait && <MiniMap
          pannable
          zoomable
          className="mm-minimap"
          nodeColor={(n) => {
            const data = n.data as Partial<MMNode['data']> | undefined
            return (data?.g && KIND_HEX[data.g.kind]) || '#AAB4C2'
          }}
          nodeStrokeWidth={0}
        />}
        <Controls showInteractive={false} className="mm-controls" />
        {flowActive && flowEnabled && (
          <ViewportPortal>
            <div className="mm-flow-pulse" ref={pulseRef} aria-hidden="true" />
          </ViewportPortal>
        )}
      </ReactFlow>
      <Breadcrumb />
      {primary && !mobile && <NodeFinder />}
      {(lens === 'vram' || (lens !== 'none' && primary && !embed)) && !(flowActive && flowEnabled) && <MapSettings embed={embed || !primary} />}
      {flowEnabled && <FlowBar script={script} api={api} />}
      {doc?.fidelity === 'weights' && (
        <p className="mm-partslist">{doc.path?.length
          ? 'The arrows are worked out from the names and sizes in the files. Where a box has none, and inside a layer, the order isn’t known.'
          : 'A parts list: the files say what this model is made of, not the order it runs in.'}</p>
      )}
    </div>
  )
}
