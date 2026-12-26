/**
 * The two questions people open a map with (design doc §31), answered from the
 * same graph and planner as everything else: how does this model work, and
 * will it run on what I have. Pure functions; AnswerCard draws them.
 */
import { fmtParams } from '../fmt'
import type { GNode, GraphDoc, GraphIndex } from '../types'
import { computeCosts, LINEAR_ATTN, textConfig, VISION, type CostReport } from './cost'
import { drawn, explainParts } from './parts'
import { describe } from './describe'
import { HARDWARE, modelContext, planServing, type Plan } from './plan'
import { estimateThroughput, GPU_SPECS } from './train'

// ------------------------------------------------------------ how it works

const num = (c: Record<string, unknown>, ...keys: string[]) => {
  for (const k of keys) if (typeof c[k] === 'number') return c[k] as number
  return undefined
}

const encDec = (doc: GraphDoc) => doc.config.is_encoder_decoder === true || textConfig(doc).is_encoder_decoder === true

/** Writes text token by token from what came before: the models for which
 *  "context" and "tokens per second" mean something. */
export const generates = (doc: GraphDoc) =>
  !encDec(doc) && /ForCausalLM|LMHeadModel|ForConditionalGeneration|ForImageTextToText|ForMultimodalLM/.test(doc.architecture ?? '')

/** a list of layers by its name ("layers", "h", "transformer_blocks"); a U-Net's up_ and down_blocks are stages, not layers */
export const STACK = /(^|\.)(layers|h|blocks?|layer|(?!up_|down_|mid_)\w+_blocks|\w+_refiner)$/

/** What the text layers are made of: how many hold experts, and how many keep
 *  a running state in place of attention over every past token. */
function layerMix(doc: GraphDoc, index: GraphIndex): { layers: number; moe: number; linear: number; attn: number; mlp: number; oneJob: boolean } {
  const mix = { layers: 0, moe: 0, linear: 0, attn: 0, mlp: 0, oneJob: false }
  let two = 0 // layers that both look around and work on each token by itself
  const has = (n: GNode, test: (n: GNode) => boolean): boolean =>
    test(n) || (index.children.get(n.id) ?? []).some((k) => has(k, test))
  for (const parent of new Set(doc.repeats.map((r) => r.parent))) {
    // a stack inside a layer (a list of experts) is not a stack of layers
    if (VISION.test(parent) || !STACK.test(parent)) continue
    for (const layer of index.children.get(parent) ?? []) {
      const n = index.repeatByRep.get(layer.id)?.count ?? 1
      mix.layers += n
      const moe = has(layer, (k) => k.kind === 'moe')
      const linear = has(layer, (k) => LINEAR_ATTN.test(k.cls))
      const attn = !linear && has(layer, (k) => k.kind === 'attention')
      const mlp = !moe && has(layer, (k) => k.kind === 'mlp')
      if (moe) mix.moe += n
      if (linear) mix.linear += n
      if (attn) mix.attn += n
      if (mlp) mix.mlp += n
      if ((linear || attn) && !index.children.get(layer.id)!.every((k) => k.kind === 'norm' || has(k, (x) => x.kind === 'attention' || LINEAR_ATTN.test(x.cls)))) two += n
    }
  }
  // NemotronH: a layer is a summary, or attention, or experts, never two of them
  mix.oneJob = !two && mix.moe + mix.mlp > 0 && mix.linear + mix.attn > 0 && mix.linear + mix.attn + mix.moe + mix.mlp === mix.layers
  return mix
}

/** How many layers the part that draws has, and the one most of them look like. */
function drawingLayers(doc: GraphDoc, index: GraphIndex): { layers: number; design: GNode | null } {
  const main = doc.parts?.find((p) => p.role === 'draws')
  let layers = 0
  let design: GNode | null = null
  let most = 0
  for (const parent of new Set(doc.repeats.map((r) => r.parent))) {
    if (!main || index.byId.get(parent)?.parent !== main.name || !STACK.test(parent)) continue
    for (const layer of index.children.get(parent) ?? []) {
      const n = index.repeatByRep.get(layer.id)?.count ?? 1
      layers += n
      if (n > most) [most, design] = [n, layer]
    }
  }
  return { layers, design }
}

/** Without the model's code: the main path, when the files settle one (doc.path). */
function explainPath(doc: GraphDoc, index: GraphIndex): string[] {
  const [entry, stack, ...rest] = doc.path ?? []
  if (!stack) return ['This model’s code isn’t available here, so the map shows the tensors it stores, not how they work together.']
  const layers = (index.children.get(stack) ?? []).reduce((s, k) => s + (index.repeatByRep.get(k.id)?.count ?? 1), 0)
  const vocab = index.byId.get(entry)?.weight_shapes?.weight?.[0]
  const scores = rest.some((id) => index.byId.get(id)?.kind === 'head') && vocab
  return [
    ...(picturesJoin(doc) ? ['Images are cut into pieces and turned into tokens that join the text.'] : []),
    `Text goes in as tokens and passes through ${layers} layers${scores ? `. It comes out as a score for each of the ${vocab.toLocaleString('en-US')} tokens the model knows` : ''}.`,
    'This model’s code isn’t available here: the map shows what each layer holds, not how it works inside.',
  ]
}

/** something besides the text's own table leads into the layers */
export const picturesJoin = (doc: GraphDoc): boolean => {
  const [entry, stack] = doc.path ?? []
  const holds = (id: string, m?: string) => m === id || !!m?.startsWith(`${id}.`)
  return !!stack && doc.edges.some((e) => holds(e.dst, stack) && !holds(e.src, entry))
}

/** The model in two to four plain sentences. Says only what the config and the
 *  module tree show; a model nobody can instantiate gets told as much. */
export function explain(doc: GraphDoc, index: GraphIndex, rep: CostReport): string[] {
  if (doc.fidelity === 'weights') return explainPath(doc, index)
  if (drawn(doc)) {
    const { layers, design } = drawingLayers(doc, index)
    const said = design && describe(design, doc, index).what
    return explainParts(doc, index, layers, said?.startsWith('One layer. ') ? said.slice('One layer. '.length) : null)
  }
  const top = doc.config
  const c = textConfig(doc)
  const arch = doc.architecture ?? ''
  const text = doc.nodes.filter((n) => !VISION.test(n.id))
  const mix = layerMix(doc, index)
  const layers = num(c, 'num_hidden_layers', 'n_layer', 'n_layers', 'num_layers') ?? (mix.oneJob ? mix.layers : undefined)
  const sameDesign = doc.repeats.some((r) => r.count === layers && !VISION.test(r.parent))
  const through = layers ? `${layers} layers${sameDesign ? ' of the same design' : ''}` : 'its layers'
  const speech = /whisper|speech|asr|transcribe/i.test(arch) || num(c, 'num_mel_bins') != null
  const out: string[] = []

  let looks: string | null
  if (encDec(doc)) {
    out.push(`An encoder reads the whole ${speech ? 'recording' : 'text'} at once. A decoder then writes the answer one token at a time, looking back at what the encoder read.`)
    looks = 'looks at the others'
  } else if (generates(doc)) {
    const joins = [top.vision_config && 'images', top.audio_config && 'sound'].filter(Boolean).join(' and ')
    if (joins) out.push(`${joins[0].toUpperCase()}${joins.slice(1)} ${joins === 'sound' ? 'is' : 'are'} cut into pieces and turned into tokens that join the text.`)
    out.push(`${joins ? 'Everything' : 'Text goes in as tokens,'} passes through ${through} and comes out as a guess at the next token.`)
    looks = 'looks back at the ones before it'
  } else if (/ImageClassification|ViT|Dinov|Siglip|CLIPVision/.test(arch)) {
    out.push(`The image is cut into patches, which pass through ${through} and come out as a description of the picture in numbers.`)
    looks = null
  } else if (num(c, 'vocab_size')) {
    out.push(`Text goes in as tokens, passes through ${through}, and every token comes out as numbers that reflect the whole text.`)
    looks = 'looks at all the others'
  } else {
    out.push(`The input passes through ${through}.`)
    looks = null
  }

  const experts = num(c, 'num_experts', 'n_routed_experts', 'num_local_experts')
  const topk = num(c, 'num_experts_per_tok', 'moe_top_k', 'num_experts_per_token')
  if (looks && mix.oneJob) {
    out.push([
      'Each layer does one thing.',
      mix.attn ? `In ${mix.attn}, a token ${looks} (attention).` : '',
      mix.linear ? `${mix.linear} keep a running summary of the text${mix.attn ? ' instead' : ''}, which keeps long texts cheap.` : '',
      mix.moe ? `In ${mix.moe}, a token is sent to ${experts && topk ? `${topk} of ${experts}` : 'a few'} specialists (experts).` : '',
      mix.mlp ? `In ${mix.mlp}, it is worked on by itself (MLP).` : '',
    ].filter(Boolean).join(' '))
  } else if (looks && text.some((n) => n.kind === 'attention')) {
    const alone = 'is worked on by itself (MLP)'
    const partly = mix.moe > 0 && mix.moe < mix.layers
    const then = !experts || !topk ? alone
      : `is sent to ${topk} of ${experts} specialists (experts)${partly ? ` in ${mix.moe} of the ${mix.layers} layers and ${alone} in the rest` : ''}`
    out.push(`In each layer a token first ${looks} (attention), then ${then}.`)
  }
  if (experts && rep.root.activeParams < 0.5 * doc.params_total) {
    const active = fmtParams(Number(rep.root.activeParams.toPrecision(2))).replace(/\.0+(?=\D)/, '')
    out.push(`So of its ${fmtParams(doc.params_total)} parameters, about ${active} work on any one token.`)
  }
  if (!mix.oneJob && mix.linear > 0 && mix.linear < mix.layers)
    out.push(`${mix.linear} of the ${mix.layers} layers keep a running summary instead of every past token, which keeps long texts cheap.`)
  return out
}

// --------------------------------------------------------- can I run it

/** weight precisions to fall back through, gentlest first */
const PRECISIONS: [string, number][] = [['bf16', 2], ['int8', 1], ['int4', 0.5]]
const COUNTS = [2, 4, 8, 16]

export interface Fit {
  /** 'stored' = as published */
  weights: string
  count: number
  plan: Plan
}

export interface Hardware {
  name: string
  mem: number
  headroom: number
}

export const isMac = (name: string) => name.startsWith('Mac ')
/** "RTX 4090 24GB" → "RTX 4090"; names that are only a size stay whole */
export const shortName = (name: string) => (isMac(name) ? name : name.replace(/ \d+GB$/, ''))

/** what is asked of the model while it runs; the cache is kept at `bytes` */
export interface Load { T: number; B: number; dtypeLabel: string; bytes: number }

function planAt(doc: GraphDoc, index: GraphIndex, hw: Hardware, weights: string, count: number, load: Load): Fit {
  const plan = planServing(doc, index, {
    ...load, gpus: count, gpuMemoryGb: hw.mem, tp: count, pp: 1, headroom: hw.headroom, weights, weightBytes: PRECISIONS.find(([w]) => w === weights)?.[1],
  })
  return { weights, count, plan }
}

/** As published, then every precision that would make this checkpoint clearly
 *  smaller: a Q4 file is already int4, give or take its scales. */
function ladder(doc: GraphDoc, index: GraphIndex, hw: Hardware, load: Load): Fit[] {
  const out = [planAt(doc, index, hw, 'stored', 1, load)]
  for (const [w] of PRECISIONS) {
    const f = planAt(doc, index, hw, w, 1, load)
    if (f.plan.weightBytes < 0.8 * out[out.length - 1].plan.weightBytes) out.push(f)
  }
  return out
}

/** The gentlest quantization that puts the model on one device, if any does. */
export function quantizedFit(doc: GraphDoc, index: GraphIndex, hw: Hardware, load: Load): Fit | null {
  return ladder(doc, index, hw, load).slice(1).find((f) => f.plan.fits) ?? null
}

export interface Answer {
  /** the least-changed way to run it on one device; null when nothing fits */
  one: Fit | null
  /** when one device is not enough: as published, and at the smallest precision */
  many: Fit[]
  /** when a Mac is too small (they don't gang up): the smallest one that isn't */
  biggerMac: { name: string; weights: string } | null
  /** a generator's parts run one after another: the gentlest way its biggest one
   *  fits when only the part at work is on the GPU; null when nothing is gained */
  turns: { weights: string; part: string; gb: number } | null
  /** GB of GPU memory it takes, whatever the hardware */
  needs: { weights: string; gb: number }[]
  /** rough decode speed of `one`; null when the hardware's bandwidth isn't known */
  tokensPerSec: number | null
  /** tokens assumed in the conversation */
  T: number
  /** only the stored tensors are known: no cache, no activations */
  weightsOnly: boolean
}

export function canRun(doc: GraphDoc, index: GraphIndex, hw: Hardware): Answer {
  const T = Math.min(4096, modelContext(doc) ?? 4096)
  const load: Load = { T, B: 1, dtypeLabel: 'bf16', bytes: 2 }
  const options = ladder(doc, index, hw, load)
  const one = options.find((f) => f.plan.fits) ?? null
  const smallest = options[options.length - 1]
  const many: Fit[] = []
  if (!one && !isMac(hw.name) && !drawn(doc)) {
    for (const w of new Set(['stored', smallest.weights])) {
      const f = COUNTS.map((n) => planAt(doc, index, hw, w, n, load)).find((x) => x.plan.fits)
      if (f) many.push(f)
    }
  }
  const mac = !one && isMac(hw.name)
    ? HARDWARE.flatMap((h) => h.items).find(([name, mem]) => isMac(name) && planAt(doc, index, { ...hw, mem }, smallest.weights, 1, load).plan.fits)
    : undefined
  const gb = (f: Fit) => Math.ceil(f.plan.stages[0].totalBytesPerGpu / (1 - hw.headroom) / 2 ** 30)
  const weightsOnly = doc.fidelity === 'weights' || drawn(doc)
  const speed = one && generates(doc) && !weightsOnly && GPU_SPECS[hw.name]
    ? estimateThroughput(doc, index, hw.name, { T, weights: one.weights, weightBytes: one.plan.request.weightBytes })
    : null
  return {
    one, many, T, weightsOnly, turns: inTurns(doc, index, hw, options, one, load),
    biggerMac: mac ? { name: mac[0], weights: smallest.weights } : null,
    needs: (smallest === options[0] ? [options[0]] : [options[0], smallest]).map((f) => ({ weights: f.weights, gb: gb(f) })),
    tokensPerSec: speed && Number.isFinite(speed.decodeTokPerSecB1) ? speed.decodeTokPerSecB1 : null,
  }
}

function inTurns(doc: GraphDoc, index: GraphIndex, hw: Hardware, options: Fit[], one: Fit | null, load: Load): Answer['turns'] {
  if ((doc.parts?.length ?? 0) < 2 || isMac(hw.name)) return null // a Mac's memory is shared: nothing to take turns on
  for (const f of options) {
    if (f === one) return null
    const cost = computeCosts(doc, index, { ...load, weights: f.weights, weightBytes: f.plan.request.weightBytes })
    const sizes = doc.parts!.map((p): [string, number] => [p.name, cost.byNode.get(p.name)?.paramBytes ?? 0])
    const [part, bytes] = sizes.reduce((a, b) => (b[1] > a[1] ? b : a))
    if (bytes <= hw.mem * 2 ** 30 * (1 - hw.headroom)) return { weights: f.weights, part, gb: Math.ceil(bytes / (1 - hw.headroom) / 2 ** 30) }
  }
  return null
}

/** Estimates this rough get two digits, and none past what anyone can read. */
export function fmtSpeed(t: number): string {
  if (t > 200) return 'over 200 tokens/s'
  if (t < 1) return 'under 1 token/s'
  const step = 10 ** Math.max(0, Math.floor(Math.log10(t)) - 1)
  return `roughly ${Math.round(t / step) * step} tokens/s`
}

/** "its full 40,960-token context" / "about 76,000 tokens of context" */
export function fmtContext(p: Plan): string | null {
  if (!p.maxContextTokens) return null
  if (p.maxContextTokens < p.memoryContextTokens) return `its full ${p.maxContextTokens.toLocaleString('en-US')}-token context`
  const step = 10 ** Math.max(0, Math.floor(Math.log10(p.maxContextTokens)) - 1)
  return `about ${(Math.floor(p.maxContextTokens / step) * step).toLocaleString('en-US')} tokens of context`
}
