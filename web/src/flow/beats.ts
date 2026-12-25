import type { GraphDoc, GraphIndex } from '../types'
import { STACK } from '../analytics/answer'
import { partOf } from '../analytics/parts'
import { caption, isPassing } from './captions'

/** One animation beat: the pulse dwells on a visible node, showing real
 *  tensor shapes from the trace. Consecutive trace steps that land on the
 *  same visible node (e.g. everything inside a collapsed block) compress
 *  into a single beat; passes through a repeat stack keep a member counter
 *  ("layer 12 / 36") instead of expanding into 36× the beats. */
export interface BeatMember {
  index: string
  /** which layer of the whole stack, and how many there are */
  ordinal: number
  count: number
}

export interface Beat {
  node: string
  member?: BeatMember
  /** run through without a stop (norms, position signals): the caption of the last stop stays */
  passing?: boolean
  /** one more layer like the one just shown: only the counter moves */
  again?: boolean
  inShapes: number[][]
  outShapes: number[][]
  start: number
  dur: number
}

export interface FlowScript {
  beats: Beat[]
  total: number
}

// Time goes to what there is to understand (§33). A stop lasts as long as its
// sentence takes to read; what lies between stops is passed; and a layer is
// shown once — an opened block part by part — with the rest of the stack
// counted on the stack as a whole. (Lighting each design of a mixed stack in
// turn would flash ten times a second.)
const PASSING = 0.35 // seconds, at 1×
const STACK_BUDGET = 2 // for all the further layers of one stack
const MIN_BEAT = 0.02
const dwell = (text: string) => Math.min(5.5, Math.max(1.4, 0.6 + 0.2 * text.split(/\s+/).length))

export function buildFlowScript(
  doc: GraphDoc,
  index: GraphIndex,
  expanded: Set<string>,
): FlowScript {
  if (!doc.trace.length) return { beats: [], total: 0 }
  // outermost repeats first, so the member counter reflects the layer stack
  // rather than e.g. an expert stack nested inside it
  const repeats = [...doc.repeats].sort((a, b) => a.parent.length - b.parent.length)

  const isVisible = (id: string): boolean => {
    let p = index.byId.get(id)?.parent
    while (p != null && p !== '') {
      if (!expanded.has(p)) return false
      p = index.byId.get(p)?.parent ?? null
    }
    return true
  }

  const layersIn = (stack: string) =>
    (index.children.get(stack) ?? []).reduce((n, k) => n + (index.repeatByRep.get(k.id)?.count ?? 1), 0)

  const climbToVisible = (id: string): string | null => {
    let cur = id
    while (cur !== '') {
      if (index.byId.has(cur) && isVisible(cur)) return cur
      cur = cur.includes('.') ? cur.slice(0, cur.lastIndexOf('.')) : ''
    }
    return null
  }

  /** Trace node → (visible node, member pass). Collapsed members rewrite to
   *  the representative ("layers.12.x" → "layers.0.x") before climbing. */
  const mapNode = (
    tid: string,
  ): { vid: string; key: string | null; member?: BeatMember; stack?: string; nth?: number } | null => {
    let id = tid
    let member: BeatMember | undefined
    let key: string | null = null
    let rep: string | null = null // the outermost stack's representative block
    let stack: string | undefined
    let nth = 0
    let changed = true
    while (changed) {
      changed = false
      for (const r of repeats) {
        const pfx = r.parent + '.'
        if (!id.startsWith(pfx)) continue
        const seg = id.slice(pfx.length).split('.', 1)[0]
        const ordinal = r.members.indexOf(seg)
        if (ordinal === -1) continue
        // two blocks of the same make inside a decoder's stage are not layers to count
        if (!member && STACK.test(r.parent) && !/decodes|sounds/.test(partOf(doc, r.parent)?.role ?? '')) {
          const n = Number(seg)
          member = { index: seg, ordinal: Number.isInteger(n) ? n + 1 : ordinal + 1, count: layersIn(r.parent) }
          key = `${r.parent}#${seg}`
          rep = r.representative
          stack = r.parent
          nth = ordinal + 1
        }
        const repLeaf = r.representative.slice(pfx.length)
        if (seg !== repLeaf) {
          id = r.representative + id.slice(pfx.length + seg.length)
          changed = true
        }
      }
    }
    // the layers are on screen one design each: the first of a design is shown
    // there, every further one is counted on the stack
    if (stack != null && nth > 1 && rep != null && isVisible(rep) && index.byId.has(stack)) return { vid: stack, key, member, stack, nth }
    const vid = climbToVisible(id)
    if (vid == null || vid === '') return null
    // expanded containers don't dwell — their internals carry the animation
    const kids = index.children.get(vid) ?? []
    if (kids.length && expanded.has(vid)) return null
    return { vid, key, member, stack, nth }
  }

  type Run = Beat & { _key: string | null; _stack?: string }
  const shown = new Set<string>()
  const runs: Run[] = []
  for (const t of doc.trace) {
    const m = mapNode(t.node)
    if (!m) continue
    const last = runs[runs.length - 1]
    if (last && last.node === m.vid && last._key === m.key) {
      last.outShapes = t.outputs.length ? t.outputs : last.outShapes
      continue
    }
    runs.push({
      node: m.vid,
      member: m.member,
      inShapes: t.inputs,
      outShapes: t.outputs,
      start: 0,
      dur: 0,
      _key: m.key,
      _stack: m.stack,
    })
    // nothing is explained twice. Coming back to the stack, or to a closed box
    // around it, is one more layer; coming back to any other part is passing
    const r = runs[runs.length - 1]
    const holdsStack = m.stack != null && (m.vid === m.stack || m.stack.startsWith(m.vid + '.'))
    r.again = holdsStack && ((m.nth ?? 0) > 1 || shown.has(m.vid))
    r.passing = !r.again && shown.has(m.vid)
    shown.add(m.vid)
  }

  const further: Record<string, number> = {}
  for (const b of runs) if (b.again) further[b._stack!] = (further[b._stack!] ?? 0) + 1
  let t = 0
  for (const b of runs) {
    const node = index.byId.get(b.node)!
    b.passing ||= !b.again && isPassing(node, doc, index)
    b.dur = b.again ? Math.max(STACK_BUDGET / further[b._stack!], MIN_BEAT)
      : b.passing ? PASSING : dwell(caption(node, doc, index, b) ?? '')
    b.start = t
    t += b.dur
  }
  // two or three further layers go by faster than a sentence about them
  for (let i = 0; i < runs.length; ) {
    let j = i
    while (j < runs.length && runs[j].again) j++
    if (j > i && runs[j - 1].start + runs[j - 1].dur - runs[i].start < 1) for (let k = i; k < j; k++) runs[k].passing = true
    i = j + 1
  }
  return { beats: runs.map(({ _key, _stack, ...b }) => b), total: t }
}
