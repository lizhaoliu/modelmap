import { createContext, useContext } from 'react'
import { create, type StoreApi, type UseBoundStore } from 'zustand'
import { fetchGraph, normalizeModelId } from './api'
import { buildIndex, type GraphDoc, type GraphIndex } from './types'

export type DiffStatus = 'same' | 'changed' | 'added' | 'removed' | 'inside'

export interface State {
  doc: GraphDoc | null
  index: GraphIndex | null
  loading: string | null // model id being loaded
  error: string | null
  errorModel: string | null // id whose load failed, for the retry button
  clearError: (o?: { keepUrl?: boolean }) => void
  expanded: Set<string>
  selected: string | null
  /** container just opened — the canvas frames it once, then clears this */
  lastExpanded: string | null
  clearLastExpanded: () => void
  /** transient message (render-budget collapses, copied links, …) */
  toast: string | null
  setToast: (msg: string | null) => void
  /** compare mode: per-node diff status for this side (set by the compare view) */
  diff: Map<string, DiffStatus> | null
  setDiff: (d: Map<string, DiffStatus> | null) => void
  /** compare mode: apply an expansion set computed elsewhere (linked expansion) */
  setExpanded: (e: Set<string>) => void
  loadModel: (id: string, opts?: { push?: boolean }) => Promise<void>
  /** render a graph document handed to us directly (drag-and-drop of a
   *  `modelmap dump` file) — no server round trip, no URL claim */
  loadDocFromFile: (doc: GraphDoc, filename: string) => void
  /** the current doc came from a dropped file (server-side APIs won't have it) */
  fileDoc: boolean
  toggleExpand: (id: string) => void
  expand: (id: string) => void
  expandMany: (ids: string[]) => void
  /** open every ancestor of a module, select it and frame it (node finder, deep links) */
  reveal: (id: string) => void
  collapse: (id: string) => void
  select: (id: string | null) => void
}

/** Containers open by default: the root and its immediate container children.
 *  Vision-language models get one more level — their depth-2 children are the
 *  vision tower and the language model, each of which is the real story.
 *
 *  With `openBlock`, the model's main repeated stack opens onto one
 *  representative block as well. A first view of ten closed boxes answers
 *  "what are the parts" but not the question people arrive with — "what is
 *  inside a block?" — which used to sit two clicks deep behind a ×N badge. */
export function defaultExpanded(index: GraphIndex, doc: GraphDoc, openBlock = false): Set<string> {
  const out = new Set<string>()
  if (doc.parts?.length) {
    // a generator: every part on one line, and the one that draws opened. Its
    // text encoder is a language model of its own, a click away
    out.add('')
    const draws = doc.parts.find((p) => p.role === 'draws')
    if (draws?.name) out.add(draws.name)
    const block = openBlock ? blockToOpen(index, out) : null
    if (block) for (const id of [block.stack, block.representative]) out.add(id)
    return out
  }
  if (doc.path?.length) {
    // only the names are known: the main path in one line, and no box opened
    // that is not on the way to it
    for (const id of doc.path) for (let p = index.byId.get(id)?.parent; p; p = index.byId.get(p)?.parent) out.add(p)
  }
  const isVLM = doc.config.vision_config != null
  for (const [id, kids] of index.children.entries()) {
    if (id === null || !kids.length) continue
    const node = index.byId.get(id)
    if (!node) continue
    if (doc.path?.length) continue
    if (node.depth <= 1) out.add(id)
    else if (isVLM && node.depth === 2 && !index.repeatsByParent.has(id) && kids.length >= 2) out.add(id)
  }
  out.add('')
  if (openBlock) {
    const block = blockToOpen(index, out)
    if (block) {
      out.add(block.stack)
      out.add(block.representative)
    }
  }
  return out
}

/** Which block to show opened on first view, or null when opening one would
 *  cost more than it explains. Opening a stack reveals one node per repeated
 *  design plus every unique sibling; a uniform stack (one design, ×36) or a
 *  two-design one (DeepSeek-V3's 3 dense + 58 MoE) stays a tidy column, while
 *  an interleaved model with a dozen designs becomes a wall of boxes — those
 *  keep the compact view, and the ×N badge still opens them on request. */
export function blockToOpen(
  index: GraphIndex,
  expanded: Set<string>,
): { stack: string; representative: string } | null {
  const stack = mainStack(index, expanded)
  if (!stack) return null
  const runs = index.repeatsByParent.get(stack) ?? []
  const shown = (index.children.get(stack) ?? []).length // representatives + unique siblings
  if (!runs.length || runs.length > 2 || shown > 3) return null
  const main = runs.reduce((a, b) => (b.count > a.count ? b : a))
  const inside = (index.children.get(main.representative) ?? []).length
  if (!inside || inside > 12) return null
  return { stack, representative: main.representative }
}

/** The repeat stack that *is* the model: the heaviest ×N container visible
 *  under `expanded` (the decoder layers of an LLM, the language model's
 *  layers in a VLM rather than its smaller vision tower). */
export function mainStack(index: GraphIndex, expanded: Set<string>): string | null {
  let best: string | null = null
  let bestParams = -1
  for (const id of index.repeatsByParent.keys()) {
    const node = index.byId.get(id)
    if (!node) continue
    // visible only if every ancestor is open
    let cur = node.parent
    let visible = true
    while (cur != null && cur !== '') {
      if (!expanded.has(cur)) {
        visible = false
        break
      }
      cur = index.byId.get(cur)?.parent ?? null
    }
    if (visible && node.params > bestParams) {
      best = id
      bestParams = node.params
    }
  }
  return best
}

/** Room for an opened block without shrinking the whole map to a thumbnail:
 *  phones, small embeds and split panes keep the compact first view. */
function roomForBlock(): boolean {
  return typeof window !== 'undefined' && window.innerWidth >= 1100 && window.innerHeight >= 620
}

/** Design doc §10 render budget: never mount more than this many nodes.
 *  When an expansion would exceed it, the least recently opened containers
 *  (never the one just opened, nor its ancestors) are collapsed, with a toast. */
export const RENDER_BUDGET = 300
const openOrder: string[] = [] // least-recent first

function countVisible(index: GraphIndex, expanded: Set<string>): number {
  let n = 0
  const walk = (parent: string) => {
    for (const c of index.children.get(parent) ?? []) {
      n++
      if (expanded.has(c.id)) walk(c.id)
    }
  }
  walk('')
  return n
}

function enforceBudget(state: State, expanded: Set<string>, opened: string | null): Set<string> {
  const { index } = state
  if (!index) return expanded
  for (const id of expanded) if (!openOrder.includes(id)) openOrder.push(id)
  for (let i = openOrder.length - 1; i >= 0; i--) if (!expanded.has(openOrder[i])) openOrder.splice(i, 1)
  const protect = new Set<string>([''])
  if (opened) {
    let cur: string | null = opened
    while (cur != null) {
      protect.add(cur)
      cur = index.byId.get(cur)?.parent ?? null
    }
  }
  let collapsed = 0
  while (countVisible(index, expanded) > RENDER_BUDGET) {
    const victim = openOrder.find((id) => !protect.has(id) && expanded.has(id))
    if (!victim) break
    expanded.delete(victim)
    openOrder.splice(openOrder.indexOf(victim), 1)
    collapsed++
  }
  if (collapsed) {
    setTimeout(() =>
      useStore.getState().setToast(
        `Collapsed ${collapsed} container${collapsed > 1 ? 's' : ''} to stay under ${RENDER_BUDGET} visible modules`,
      ),
    )
  }
  return expanded
}

export interface StoreOptions {
  /** write ?sel= and push /m/{id} history — only the primary store should */
  syncUrl: boolean
  /** open the main stack's representative block on load (the single-model
   *  view; compare panes stay compact so the two sides line up at a glance) */
  openBlock?: boolean
}

export type GraphStore = UseBoundStore<StoreApi<State>>

export function createGraphStore(opts: StoreOptions): GraphStore {
  return create<State>((set, get) => ({
  doc: null,
  index: null,
  loading: null,
  error: null,
  errorModel: null,
  clearError(o) {
    const { errorModel, doc, fileDoc } = get()
    set({ error: null, errorModel: null })
    // a link that failed leaves its address behind: name what is on screen now
    if (opts.syncUrl && !o?.keepUrl && errorModel && location.pathname === `/m/${errorModel}`) {
      history.replaceState({}, '', doc && !fileDoc ? `/m/${doc.model_id}` : '/')
    }
  },
  expanded: new Set(),
  selected: null,
  lastExpanded: null,
  clearLastExpanded: () => set({ lastExpanded: null }),
  toast: null,
  setToast: (msg) => {
    set({ toast: msg })
    if (msg) setTimeout(() => get().toast === msg && set({ toast: null }), 3200)
  },

  fileDoc: false,

  loadDocFromFile(doc, filename) {
    if (!Array.isArray(doc.nodes) || !doc.nodes.length || typeof doc.schema_version !== 'number') {
      get().setToast(`${filename} is not a modelmap graph document`)
      return
    }
    const index = buildIndex(doc)
    set({
      doc,
      index,
      fileDoc: true,
      loading: null,
      error: null,
      errorModel: null,
      expanded: defaultExpanded(index, doc, !!opts.openBlock && roomForBlock()),
      selected: null,
    })
    if (opts.syncUrl) {
      history.pushState({}, '', '/')
      document.title = `${(doc.model_id ?? filename).split('/').pop()} · modelmap`
    }
    get().setToast(`${doc.model_id ?? filename} loaded from ${filename} — nothing was uploaded`)
  },

  async loadModel(id, loadOpts) {
    id = normalizeModelId(id)
    if (get().loading === id) return
    set({ loading: id, error: null, errorModel: null })
    try {
      const doc = await fetchGraph(id)
      const index = buildIndex(doc)
      set({
        doc,
        index,
        fileDoc: false,
        loading: null,
        error: null,
        errorModel: null,
        expanded: defaultExpanded(index, doc, !!opts.openBlock && roomForBlock()),
        selected: null,
      })
      if (opts.syncUrl && loadOpts?.push !== false) {
        history.pushState({}, '', `/m/${id}`)
      }
      if (opts.syncUrl) document.title = `${id.split('/').pop()} · modelmap`
    } catch (e) {
      set({ loading: null, error: e instanceof Error ? e.message : String(e), errorModel: id })
    }
  },

  toggleExpand(id) {
    const expanded = new Set(get().expanded)
    if (expanded.has(id)) {
      expanded.delete(id)
      set({ expanded, lastExpanded: null })
    } else {
      expanded.add(id)
      set({ expanded: enforceBudget(get(), expanded, id), lastExpanded: id })
    }
  },

  expand(id) {
    get().expandMany([id])
  },

  expandMany(ids) {
    const { index } = get()
    const expanded = new Set(get().expanded)
    let opened: string | null = null
    for (const id of ids) {
      if (index?.children.get(id)?.length && !expanded.has(id)) {
        expanded.add(id)
        opened = opened ?? id
      }
    }
    set({ expanded: enforceBudget(get(), expanded, opened), lastExpanded: opened })
  },

  reveal(id) {
    const { index } = get()
    if (!index?.byId.has(id)) return
    const ancestors: string[] = []
    const parts = id.split('.')
    for (let i = 1; i < parts.length; i++) ancestors.push(parts.slice(0, i).join('.'))
    const expanded = new Set(get().expanded)
    for (const a of ['', ...ancestors]) if (index.children.get(a)?.length) expanded.add(a)
    set({ expanded: enforceBudget(get(), expanded, id), lastExpanded: id })
    get().select(id)
  },

  collapse(id) {
    const { index, expanded } = get()
    const next = new Set(expanded)
    if (next.has(id)) {
      next.delete(id)
    } else {
      // collapsing a leaf collapses its nearest expanded ancestor container
      const parent = index?.byId.get(id)?.parent
      if (parent == null || parent === '') return
      next.delete(parent)
    }
    set({ expanded: next })
  },

  select(id) {
    set({ selected: id })
    if (!opts.syncUrl) return
    const url = new URL(location.href)
    if (id) url.searchParams.set('sel', id)
    else url.searchParams.delete('sel')
    history.replaceState({}, '', url)
  },

  diff: null,
  setDiff: (diff) => set({ diff }),
  setExpanded: (expanded) => set({ expanded, lastExpanded: null }),
  }))
}

/** The primary store (the /m/{id} view). Compare mode creates two more. */
export const primaryStore = createGraphStore({ syncUrl: true, openBlock: true })
export const StoreContext = createContext<GraphStore>(primaryStore)

/** Components read whichever store their subtree is bound to. */
export function useStore<T>(selector: (s: State) => T): T {
  const store = useContext(StoreContext)
  return store(selector)
}
useStore.getState = () => primaryStore.getState()
