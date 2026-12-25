/**
 * Image, video and sound generators in plain words (design doc §34). The
 * document says what each part is for (`doc.parts`, from the libraries that
 * define them); every sentence here follows from that role, or from a
 * module's name and class. What none of those explain falls through to the
 * sentences all models share (describe.ts), or gets none.
 */
import type { GNode, GraphDoc, GraphIndex, Part } from '../types'
import { fmtParams } from '../fmt'

const leafOf = (id: string) => id.split('.').pop() ?? ''

/** Makes a picture, a video or sound out of noise: no tokens written one by
 *  one, so no context length, no KV cache, no tokens per second. */
export const drawn = (doc: GraphDoc) => (doc.parts?.length ?? 0) > 0

/** The part of a pipeline this module is in; for a file that holds a single
 *  part, that part. */
export function partOf(doc: GraphDoc, id: string): Part | null {
  return doc.parts?.find((p) => p.name === '' || id === p.name || id.startsWith(p.name + '.')) ?? null
}

/** A text encoder seen as the model it is, with its own config and class. */
export function asModel(doc: GraphDoc, part: Part): GraphDoc {
  const config = /Encoder/.test(part.cls) ? { ...part.config, is_encoder_decoder: false } : part.config
  return { ...doc, architecture: part.cls, config, parts: [] }
}

/** Language models read left to right even when they only serve as encoders. */
export const readsBothWays = (part: Part) =>
  /T5|Bert/i.test(part.cls) ? true : /^(CLIPText|Qwen|Llama|Gemma|Mistral|Glm|GPT|Phi|SmolLM)|ForCausalLM/.test(part.cls) ? false : null

const NOUN = { image: 'picture', video: 'video', sound: 'sound' } as const
export const made = (p: Part) => NOUN[p.makes] ?? 'picture'
const isUNet = (p: Part) => /UNet/.test(p.cls)
export const drawer = (p: Part) => (isUNet(p) ? 'U-Net' : 'transformer')
/** what attention goes over: a transformer cuts the picture up, a U-Net and a decoder keep its grid */
export const piece = (p: Part, id = '') =>
  WORDS.test(id) ? 'word' : p.makes === 'sound' || SOUND.test(id.slice(p.name.length)) ? 'moment' : p.role === 'draws' && !isUNet(p) ? 'patch' : 'spot'
/** the branch of a layer that works on the prompt, or on the sound of a video */
const WORDS = /(^|\.)(\w+_context|txt_\w+|context_refiner)(\.|$)/
const SOUND = /(^|\.)audio_/
/** where the prompt enters the part that draws */
const TEXT_IN = /^(txt_in|txt_norm|context_embedder|cap_embedder|caption_(projection|norm|embedder)|text_embedder|text_embedding|encoder_hid_proj|(context|txt|text)_refiner)$/

/** The stacks the prompt's words run through together with the picture: the
 *  arrows lead there from where the prompt comes in. */
const joined = new WeakMap<GraphDoc, Set<string>>()
function joins(id: string, doc: GraphDoc): boolean {
  let on = joined.get(doc)
  if (!on) {
    on = new Set(doc.edges.filter((e) => TEXT_IN.test(leafOf(e.src))).map((e) => e.dst))
    for (let grew = true; grew; ) {
      grew = false
      for (const e of doc.edges) if (on.has(e.src) && !on.has(e.dst)) grew = Boolean(on.add(e.dst))
    }
    joined.set(doc, on)
  }
  for (let at = id; at; at = at.slice(0, Math.max(0, at.lastIndexOf('.')))) if (on.has(at)) return true
  return false
}

const CROSS = /^(attn2|cross_attn|attn_cross)$/
const kidsOf = (n: GNode, index: GraphIndex) => index.children.get(n.id) ?? []
const has = (n: GNode, index: GraphIndex, test: (n: GNode) => boolean): boolean => test(n) || kidsOf(n, index).some((k) => has(k, index, test))
/** the prompt's words are in the same attention as the patches: it has a second set of projections for them */
const isJoint = (n: GNode, index: GraphIndex) => kidsOf(n, index).some((k) => /^(add_[qkv]_proj|to_added_qkv|add_k_proj|to_q_t|encoder_to_q)$/.test(leafOf(k.id)))

const crossIn = (n: GNode, index: GraphIndex) => has(n, index, (k) => k.kind === 'attention' && CROSS.test(leafOf(k.id)))

/** A sentence, null for "nothing true to say", undefined for "ask describe.ts". */
export function whatPart(node: GNode, part: Part, doc: GraphDoc, index: GraphIndex, isLayer: boolean): string | null | undefined {
  const { id, cls, kind } = node
  const sound = SOUND.test(id.slice(part.name.length))
  const leaf = leafOf(id).replace(/^audio_(?!to_)/, '')
  const p = sound ? 'sound' : made(part)
  const one = piece(part, id)
  const kids = kidsOf(node, index)

  if (id === part.name) {
    const draws = (doc.parts ?? []).filter((x) => x.role === 'draws')
    const turn = draws.length > 1 && part.role === 'draws' ? `The ${['first', 'second', 'third'][draws.indexOf(part)] ?? 'next'} of ${draws.length} that take turns. ` : ''
    switch (part.role) {
      case 'reads': return /image/.test(part.name) ? 'Reads the picture you give it and turns it into numbers that steer what is made.' : `Reads the prompt and turns it into numbers that steer the ${p}.`
      case 'connects': return 'Passes on what the text encoder read, in the form the next part needs.'
      case 'draws': return `${turn}Starts from pure noise and takes a little of it away at a time, steered by the prompt. The same pass runs again for every step, so this is where the time goes.`
      case 'decodes': return /audio/.test(part.name) ? 'Turns the small version of the sound into a spectrogram, a picture of which notes sound when.' : `Turns the finished small version into a full-size ${p}.`
      case 'sounds': return 'Turns the spectrogram into the sound wave you hear.'
      default: return undefined
    }
  }
  if (part.role === 'reads') return undefined

  if (/^Resnet|ResBlock|ResidualBlock/.test(cls)) return `Looks at each spot together with its neighbours${part.role === 'draws' ? ', knowing how much noise is left' : ''}.`
  if (/Downsample/.test(cls) || leaf === 'downsamplers') return 'Makes it smaller, so that the next layers take in more of it at once.'
  if (/Upsample/.test(cls) || leaf === 'upsamplers') return 'Makes it bigger again.'

  if (part.role === 'decodes') {
    if (node.parent === part.name && leaf === 'decoder') return `Unfolds the small version, stage by stage, into the full-size ${p}.`
    if (node.parent === part.name && leaf === 'encoder') return `Does the reverse: squeezes a ${p} into the small version. Used when you start from a ${p} of your own.`
    return undefined
  }
  if (part.role !== 'draws') return undefined

  // ---- what goes in, and what steers the layers
  const top = node.parent === part.name
  if (/^(down|encoder)_blocks$/.test(leaf) && top && isUNet(part)) return `Works on the ${p} at smaller and smaller sizes, to take in more of it at once.`
  if (leaf === 'mid_block' && top) return `Works on the ${p} at its smallest, where every spot can take in the whole.`
  if (leaf === 'up_blocks' && top) return 'Brings it back to full size, helped by what the way down saw at each size.'
  if (cls === 'Transformer2DModel') return 'Lets every spot look at all the others, and at the words of the prompt.'
  if (cls === 'Timesteps') return `Writes ${/^add_/.test(leaf) ? 'the size you asked for' : 'how much noise is left'} as a row of waves, a form the next step can read.`
  if (/^guidance/.test(leaf)) return 'Tells the layers how closely to follow the prompt.'
  if (/^(condition_embedder|caption_embed.*time.*)$/.test(leaf)) return 'Prepares what steers the layers: how much noise is left, and what the prompt says.'
  if (/^(time|timestep|t_embed|t_block|adaln_single|distilled_guidance|add_time_proj|add_embedding)/.test(leaf) && (top || !kids.length || kind !== 'linear'))
    return /^add_/.test(leaf) ? 'Adds the size you asked for, and a summary of the prompt, to what steers the layers.' : 'Tells the layers how much noise is left, so that they treat an early step differently from a late one.'
  if (/^(context|txt|text)_refiner$/.test(leaf)) return `A few layers for the words of the prompt alone, before they meet the ${p}.`
  if (TEXT_IN.test(leaf)) return 'Fits what the text encoder read to the width of this model.'
  if (/^(noise|img|image)_refiner$/.test(leaf)) return `A few layers for the ${p} alone, before it meets the words of the prompt.`
  if (/Rope|Rotary|PosEmbed$/i.test(cls) && !node.params) return `Works out where in the ${p} each ${one} sits, in a form attention can use to tell near from far.`
  if (top && (/^(x_embedder|all_x_embedder|img_in|conv_in|proj_in|patch_embed|patch_embedding|img_embed|visual_embeddings)$/.test(leaf) || /PatchEmbed/.test(cls))) return `Turns the noisy ${p} into numbers the layers can work with.`
  if (top && /^(proj_out|final_layer|all_final_layer|conv_out|out_layer|linear_out)$/.test(leaf)) return `Turns the numbers back into a ${p}: what to take away in this step. Then the whole pass starts again, until the noise is gone.`
  if (leaf === 'norm_out' || /AdaLayerNormContinuous/.test(cls)) return kids.length ? 'Brings the numbers to a steady scale, by an amount that depends on how much noise is left.' : undefined
  if (leaf === 'modulation' || /Modulation/.test(cls) || /AdaLayerNorm|AdaNorm/.test(cls)) return `Sets how strongly each step inside a layer counts, by how much noise is left.`

  // ---- inside the layers
  if (/^(audio_to_video|video_to_audio)/.test(leaf) && kind !== 'norm') return 'Lets sound and picture look at each other, so that they match.'
  if (kind === 'attention') {
    if (CROSS.test(leaf)) return `Lets each ${one} look at the words of the prompt. This is how the text steers the ${p}.`
    if (isJoint(node, index) || (!(node.parent && crossIn(index.byId.get(node.parent)!, index)) && joins(id, doc))) return `Every ${one} and every word of the prompt look at each other and take in what matters. This is how the text steers the ${p}.`
    return undefined
  }
  if (/^(add_[qkv]_proj|to_added_qkv|to_add_out)$/.test(leaf)) return leaf === 'to_add_out' ? 'Puts what the heads found back together for the words of the prompt.' : 'The same step for the words of the prompt, which have projections of their own.'
  if (/\.to_out\.0$/.test(id)) return `Puts what the heads found back together, one result per ${one}.`
  if (isLayer) {
    const attn = (test: (n: GNode) => boolean) => has(node, index, (n) => n.kind === 'attention' && test(n))
    const then = has(node, index, (n) => n.kind === 'moe') ? 'is sent to a few experts' : 'is worked on by itself (MLP)'
    const cross = crossIn(node, index)
    if (attn((n) => isJoint(n, index)) || (!cross && attn(() => true) && one !== 'word' && joins(id, doc))) return `One layer. Every ${one} and every word of the prompt look at each other (attention), then each ${then}.`
    if (cross) return `One layer. Each ${one} looks at all the others, then at the words of the prompt (attention), then ${then}.`
  }
  return undefined
}

const COUNT = ['no', 'one', 'two', 'three', 'four', 'five']

/** How a generator works, in a few sentences. `layers` and `inLayer` come
 *  from the module tree of the part that draws. */
export function explainParts(doc: GraphDoc, index: GraphIndex, layers: number, inLayer: string | null): string[] {
  const parts = doc.parts ?? []
  const role = (r: Part['role']) => parts.filter((p) => p.role === r)
  const draws = role('draws')
  const main = draws[0]
  const out: string[] = []
  const inside = layers && inLayer ? `It has ${layers} layers. In each, ${inLayer.replace(/^Each /, 'every ').replace(/^E/, 'e')}` : null

  if (parts[0].name === '') {
    const one = parts[0]
    const p = made(one)
    if (one.role === 'draws') {
      out.push(`This is one part of a ${p} generator: the ${drawer(one)} that starts from pure noise and takes a little of it away at a time, steered by the prompt.`)
      if (inside) out.push(inside)
      out.push(`To make a ${p} it also needs a text encoder, which reads the prompt, and a decoder (VAE), which turns the result into ${p === 'sound' ? 'sound' : 'full-size pixels'}. They come separately.`)
    } else if (one.role === 'decodes')
      out.push(`This is one part of a ${p} generator: it turns the small version the generator works on into ${p === 'sound' ? 'sound' : 'full-size pixels'}, and back.`)
    else out.push(`This is one part of a ${p} generator, not a whole one.`)
    return out
  }
  const readers = role('reads').length
  if (readers) out.push(readers === 1 ? 'A text encoder reads the prompt and turns it into numbers.' : `${COUNT[readers][0].toUpperCase()}${COUNT[readers].slice(1)} text encoders read the prompt and turn it into numbers.`)
  if (main) {
    const steer = readers ? ', steered by those numbers' : ''
    const small = role('decodes').length ? `a small version of the ${made(main)}` : `the ${made(main)}`
    out.push(draws.length === 1
      ? `A ${drawer(main)} starts from pure noise and takes a little of it away at a time${steer}, until ${small} is left.`
      : `Then ${COUNT[draws.length] ?? draws.length} ${drawer(main)}s take turns: from pure noise they take a little away at a time${steer}, until ${small} is left.`)
    if (inside && draws.length === 1) out.push(inside)
  }
  const audio = role('sounds').length > 0
  if (role('decodes').length) out.push(`A decoder (VAE) turns that into ${made(parts[0]) === 'sound' ? 'sound' : 'full-size pixels'}.${audio ? ' The sound is made alongside, and a vocoder turns it into a wave you can hear.' : ''}`)
  if (main) {
    const held = draws.reduce((n, p) => n + (index.byId.get(p.name)?.params ?? 0), 0)
    const who = draws.length === 1 ? `The ${drawer(main)} holds` : `The ${drawer(main)}s hold`
    out.push(`${who} ${fmtParams(held)} of the ${fmtParams(doc.params_total)} parameters and run${draws.length === 1 ? 's' : ''} again for every step, so that is where the time goes.`)
  }
  return out
}
