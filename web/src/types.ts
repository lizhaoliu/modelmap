// Mirrors src/modelmap/schema.py (SCHEMA_VERSION 5)

export type Fidelity = 'full' | 'structural' | 'weights'

export type Kind =
  | 'embedding' | 'attention' | 'mlp' | 'moe' | 'norm'
  | 'linear' | 'conv' | 'head' | 'container' | 'module'

export interface GNode {
  id: string
  kind: Kind
  cls: string
  parent: string | null
  depth: number
  order: number
  params: number
  dtype?: string | null
  weight_shapes?: Record<string, number[]> | null
  /** annotator output: module attributes (in_features, eps, …) + _src/_src_url */
  attrs?: Record<string, string> | null
}

export interface Repeat {
  parent: string
  representative: string
  count: number
  signature: string
  members: string[]
}

export interface GEdge {
  src: string
  dst: string
  /** "flow" (main path, default) or "aux" (side computation feeding its consumer) */
  kind?: 'flow' | 'aux'
}

export interface TraceStep {
  step: number
  node: string
  inputs: number[][]
  outputs: number[][]
}

/** One part of an image, video or sound generator (schema.py `Graph.parts`). */
export interface Part {
  /** module id of the part; "" when the document is this part alone */
  name: string
  cls: string
  role: 'reads' | 'connects' | 'draws' | 'decodes' | 'sounds' | 'other'
  makes: 'image' | 'video' | 'sound'
  config: Record<string, unknown>
}

export interface GraphDoc {
  schema_version: number
  model_id: string
  revision: string
  fidelity: Fidelity
  architecture: string | null
  params_total: number
  config: Record<string, unknown>
  nodes: GNode[]
  repeats: Repeat[]
  edges: GEdge[]
  trace: TraceStep[]
  notes: string[]
  /** "safetensors" | "gguf" | "pytorch" | null */
  weights_format?: string | null
  /** GGUF: the quant label this document describes, and every label the repo offers */
  variant?: string | null
  variants?: string[]
  /** the parts of a generator, in the order they run; empty for other models */
  parts?: Part[]
  /** a map without the model's code whose files settle the main path: the ids of
   *  [token table, layers, last norm, scores], the last two if present */
  path?: string[]
}

/** Precomputed lookups for one loaded document. */
export interface GraphIndex {
  byId: Map<string, GNode>
  children: Map<string | null, GNode[]>
  repeatByRep: Map<string, Repeat>
  /** container id → repeats among its children (a collapsed container with any
   *  renders as a "×N" stack node; DeepSeek's layers hold two runs: 3 + 58) */
  repeatsByParent: Map<string, Repeat[]>
  traceByNode: Map<string, TraceStep>
  /** dim value → semantic label ("hidden", "vocab", …); see buildDimLabels */
  dimLabels: Map<number, string>
  /** batch size of the traced dummy input (labels index 0 of activations) */
  traceBatch: number | undefined
}

/** Label tensor dims by VALUE-matching against known quantities from the
 *  config and the traced input — never by position, which breaks on
 *  transposed weights (gpt2 Conv1D) and exotic layouts. A value claimed by
 *  two different labels is left unlabeled: wrong beats unlabeled, never. */
export function buildDimLabels(doc: GraphDoc): Map<number, string> {
  // a generator's parts have widths of their own; one config cannot name them all
  if (doc.parts?.length) return new Map()
  // multimodal configs nest the language model under text_config (twin of analytics.text_config)
  const c = { ...(doc.config as Record<string, unknown>) }
  const tc = c.text_config
  if (tc && typeof tc === 'object') for (const [k, v] of Object.entries(tc as Record<string, unknown>)) if (!(k in c)) c[k] = v
  const num = (k: string) => (typeof c[k] === 'number' ? (c[k] as number) : undefined)
  const hidden = num('hidden_size') ?? num('n_embd')
  const heads = num('num_attention_heads') ?? num('n_head')
  const candidates: [number | undefined, string][] = [
    [hidden, 'hidden'],
    [num('intermediate_size'), 'ffn'],
    [num('moe_intermediate_size'), 'ffn'],
    [num('vocab_size'), 'vocab'],
    [heads, 'heads'],
    [num('num_key_value_heads'), 'kv heads'],
    [num('head_dim'), 'head dim'],
    [num('num_experts') ?? num('n_routed_experts') ?? num('num_local_experts'), 'experts'],
    [num('max_position_embeddings') ?? num('n_positions'), 'max pos'],
    [num('patch_size'), 'patch'],
  ]
  if (!num('head_dim') && hidden && heads && hidden % heads === 0) {
    candidates.push([hidden / heads, 'head dim'])
  }
  // vision towers (VLMs and ViTs): their own hidden size and patch geometry
  const v = (c.vision_config ?? {}) as Record<string, unknown>
  const vnum = (k: string) => (typeof v[k] === 'number' ? (v[k] as number) : undefined)
  candidates.push(
    [vnum('hidden_size'), 'vision hidden'],
    [vnum('intermediate_size'), 'vision ffn'],
    [vnum('num_heads') ?? vnum('num_attention_heads'), 'heads'],
    [vnum('patch_size') ?? num('patch_size'), 'patch'],
    [vnum('out_hidden_size'), 'hidden'],
  )
  const ch = vnum('in_channels') ?? vnum('num_channels')
  const ps = vnum('patch_size')
  const tps = vnum('temporal_patch_size')
  if (ch && ps && tps) candidates.push([ch * tps * ps * ps, 'patch values'])
  // the traced text input gives seq; the first vision step gives patches / image tokens
  const first = doc.trace.find((t) => !/(^|\.)(visual|vision)/.test(t.node))?.inputs?.[0]
  if (first?.length === 2) candidates.push([first[1], 'seq'])
  if (first?.length === 4) candidates.push([first[1], 'ch'], [first[2], 'px'], [first[3], 'px'])
  // the tower-level step (outermost vision node) carries the pixel input
  const visSteps = doc.trace.filter((t) => /(^|\.)(visual|vision)/.test(t.node))
  const tower = visSteps.length
    ? visSteps.reduce((a, b) => (b.node.split('.').length < a.node.split('.').length ? b : a))
    : undefined
  const vis = tower?.inputs?.[0]
  if (vis?.length === 2) candidates.push([vis[0], 'patches'])
  if (vis?.length === 4) candidates.push([vis[1], 'ch'], [vis[2], 'px'], [vis[3], 'px'])
  const towerOut = tower?.outputs?.at(-1)
  if (towerOut?.length === 2 && towerOut[0] !== vis?.[0]) candidates.push([towerOut[0], 'image tokens'])

  const map = new Map<number, string>()
  const clash = new Set<number>()
  for (const [v, label] of candidates) {
    if (v == null || v < 3 || clash.has(v)) continue // tiny values match everything
    const prev = map.get(v)
    if (prev && prev !== label) {
      map.delete(v)
      clash.add(v)
      continue
    }
    map.set(v, label)
  }
  return map
}

export function buildIndex(doc: GraphDoc): GraphIndex {
  const byId = new Map<string, GNode>()
  const children = new Map<string | null, GNode[]>()
  for (const n of doc.nodes) {
    byId.set(n.id, n)
    // weights-view graphs have no "" root module — their top-level nodes carry
    // parent null; normalize them under '' so the canvas treats them as roots
    const key = n.parent ?? (n.id === '' ? null : '')
    const list = children.get(key) ?? []
    list.push(n)
    children.set(key, list)
  }
  for (const list of children.values()) list.sort((a, b) => a.order - b.order)
  const repeatByRep = new Map(doc.repeats.map((r) => [r.representative, r]))
  const repeatsByParent = new Map<string, Repeat[]>()
  for (const r of doc.repeats) repeatsByParent.set(r.parent, [...(repeatsByParent.get(r.parent) ?? []), r])
  const traceByNode = new Map<string, TraceStep>()
  for (const t of doc.trace) if (!traceByNode.has(t.node)) traceByNode.set(t.node, t)
  return {
    byId,
    children,
    repeatByRep,
    repeatsByParent,
    traceByNode,
    dimLabels: buildDimLabels(doc),
    // batch comes from the main (text / image) forward, not a separately traced vision tower
    traceBatch: (doc.trace.find((t) => !/(^|\.)(visual|vision)/.test(t.node)) ?? doc.trace[0])?.inputs?.[0]?.[0],
  }
}
