/**
 * What a module does, in words someone who never read the code can follow
 * (design doc §32). Every sentence follows from the module's place in the
 * tree, its name and class, or its shapes; a part none of those explain gets
 * no sentence — the panel's facts still stand, and a guess would not.
 */
import { fmtPct } from '../fmt'
import type { GNode, GraphDoc, GraphIndex } from '../types'
import { generates, STACK } from './answer'
import { fmtInt, LINEAR_ATTN, textConfig, VISION } from './cost'
import { asModel, partOf, piece, readsBothWays, whatPart } from './parts'

const num = (c: Record<string, unknown>, ...keys: string[]) => {
  for (const k of keys) if (typeof c[k] === 'number') return c[k] as number
  return undefined
}
const leafOf = (id: string) => id.split('.').pop() ?? ''
const encDec = (doc: GraphDoc) => doc.config.is_encoder_decoder === true || textConfig(doc).is_encoder_decoder === true
const isImage = (doc: GraphDoc, id: string) => VISION.test(id) || /ImageClassification|ViT|Dinov|Siglip|CLIPVision/.test(doc.architecture ?? '')
const isSpeech = (doc: GraphDoc) => /whisper|speech|asr/i.test(doc.architecture ?? '')
const inEncoder = (id: string) => /(^|\.)encoder(\.|$)/.test(id)

/** What attention at this node can see: 'back' = only what came before,
 *  'all' = everything, null = the model's code isn't there to tell. */
export function sight(node: GNode, doc: GraphDoc): 'back' | 'all' | null {
  if (isImage(doc, node.id)) return 'all'
  const part = partOf(doc, node.id)
  if (part) {
    const both = part.role === 'reads' ? readsBothWays(part) : true
    return both == null ? null : both ? 'all' : 'back'
  }
  if (encDec(doc)) return inEncoder(node.id) ? 'all' : 'back'
  if (doc.fidelity === 'weights' || !doc.architecture) return null
  return generates(doc) ? 'back' : 'all'
}

/** the stacked layer this node is (in), if any */
function layerOf(node: GNode, index: GraphIndex): GNode | null {
  let found: GNode | null = null
  for (let n: GNode | undefined = node; n; n = n.parent != null ? index.byId.get(n.parent) : undefined)
    if (n.parent != null && index.repeatsByParent.has(n.parent) && STACK.test(n.parent)) found = n
  return found
}

function what(node: GNode, whole: GraphDoc, index: GraphIndex): string | null {
  const { id, kind, cls } = node
  const part = partOf(whole, id)
  if (part) {
    const said = whatPart(node, part, whole, index, layerOf(node, index)?.id === id)
    if (said !== undefined) return said
  }
  const doc = part ? asModel(whole, part) : whole
  const root = part?.name ?? ''
  const leaf = leafOf(id)
  const kids = index.children.get(id) ?? []
  const c = textConfig(doc)
  const vision = isImage(doc, id)
  const vc = (VISION.test(id) ? doc.config.vision_config ?? {} : doc.config) as Record<string, unknown>
  const one = part && part.role !== 'reads' ? piece(part, id) : vision ? 'patch' : isSpeech(doc) && inEncoder(id) ? 'moment of the recording' : 'token'
  const io = index.traceByNode.get(id)
  const last = (shapes?: number[][]) => shapes?.[0]?.at(-1)
  const table = Object.values(node.weight_shapes ?? {}).find((w) => w.length === 2)
  // an untraced nn.Linear still says it in its weight: [out, in]
  const wide = { in: last(io?.inputs) ?? (cls === 'Linear' ? table?.[1] : undefined), out: last(io?.outputs) ?? (cls === 'Linear' ? table?.[0] : undefined) }
  const has = (n: GNode, test: (n: GNode) => boolean): boolean => test(n) || (index.children.get(n.id) ?? []).some((k) => has(k, test))
  const above = (test: (n: GNode) => boolean) => {
    for (let n = node.parent != null ? index.byId.get(node.parent) : undefined; n; n = n.parent != null ? index.byId.get(n.parent) : undefined) if (test(n)) return true
    return false
  }
  const isLinearAttn = (n: GNode) => LINEAR_ATTN.test(n.cls)
  const inLinearAttn = above(isLinearAttn)
  const inAttention = above((n) => n.kind === 'attention') || inLinearAttn
  const isMlp = (n: GNode) => n.kind === 'mlp' || /LayerFF$|ActDense$/.test(n.cls) // T5 names its MLP by its layers
  const inMlp = above((n) => isMlp(n) || n.kind === 'moe')
  const view = sight(node, whole)
  const looks = view === 'back' ? 'looks back at the ones before it' : view === 'all' ? 'looks at all the others' : 'looks at other ones'
  const layerCount = (p: string) => (index.children.get(p) ?? []).reduce((s, k) => s + (index.repeatByRep.get(k.id)?.count ?? 1), 0)
  const stack = (p: string) => `The ${layerCount(p)} layers, one after another. Each works on what the one before it made.`
  const E = num(c, 'num_experts', 'n_routed_experts', 'num_local_experts')
  const K = num(c, 'num_experts_per_tok', 'moe_top_k', 'num_experts_per_token')

  if (id === '') return 'The whole model.'
  if (whole.path?.length) { // no code: the main path was read off the files
    const rows = whole.path[0] === id || kind === 'head' ? table : undefined
    if (rows && id === whole.path[0]) return `Turns each token into ${fmtInt(rows[1])} numbers by looking up its row in a table of ${fmtInt(rows[0])}.`
    if (rows && id === whole.path.at(-1)) return `Turns the final numbers into a score for each of the ${fmtInt(rows[0])} tokens the model knows.`
    if (id === whole.path[1]) return stack(id)
  }
  if (/dropout/i.test(cls) || /dropout$/.test(leaf)) return 'Does nothing when the model runs; it only matters in training.'
  if (/Loss$/.test(cls)) return 'Measures how wrong the model is. Used in training only.'
  if (/rotary/i.test(cls) || /^rotary/.test(leaf)) return `Works out where each ${one} stands, in a form attention can use to tell near from far.`

  // ---- attention, and the steps inside it
  if (isLinearAttn(node)) return 'Keeps a running summary of the text so far and updates it with each token, instead of looking back at every past one. That keeps long texts cheap.'
  if (kind === 'attention') {
    if (/cross_?attention|EncDecAttention|encoder_attn/i.test(`${leaf} ${cls}`)) return `Lets the token being written look at what the encoder read, and take in what matters.`
    const heads = vision ? num(vc, 'num_heads', 'num_attention_heads') : num(c, 'num_attention_heads', 'n_head', 'n_heads', 'num_heads')
    return `Each ${one} ${looks} and takes in what matters to it.${part && part.role !== 'reads' ? '' : ' This is where context comes in.'}${heads && heads > 1 ? ` It happens ${heads} times side by side (heads).` : ''}`
  }
  if (inAttention && (kind === 'linear' || kind === 'module') && !kids.length) {
    if (/^(q|query|q_proj|q_lin|to_q|query_proj)$/.test(leaf)) return `Makes the query: what each ${one} is looking for.`
    if (/^(k|key|k_proj|k_lin|to_k|key_proj)$/.test(leaf)) return `Makes the key: what each ${one} can be found by.`
    if (/^(v|value|v_proj|v_lin|to_v|value_proj)$/.test(leaf)) return `Makes the value: what each ${one} hands over to those that look at it.`
    if (/^(qkv|c_attn|in_proj_qkv|to_qkv|wqkv|qkv_proj)$/.test(leaf)) return `Makes three things for each ${one} at once: a query (what it is looking for), a key (what it can be found by) and a value (what it hands over).`
    if (leaf === 'q_a_proj') return 'Squeezes each token into a small form, the first of two steps to its query.'
    if (leaf === 'q_b_proj') return 'Unpacks that small form into the query: what each token is looking for.'
    if (/^kv_a_proj/.test(leaf)) return 'Squeezes each token’s key and value into one small summary. That summary is all the cache has to keep.'
    if (leaf === 'kv_b_proj') return 'Unpacks that summary into the key and the value.'
    if (!inLinearAttn && /^(o|o_proj|out_proj|out_lin|c_proj|to_out|wo|dense|proj)$/.test(leaf)) return `Puts what the heads found back together, one result per ${one}.`
  }
  if (kind === 'conv' && inLinearAttn) return 'Mixes each token with the few right before it.'

  // ---- experts
  if (/^(gate|router)$/.test(leaf) && /Router|Gate/i.test(cls))
    return /Hash/.test(cls) ? 'Sends each token to its experts by a fixed rule.' : E && K ? `Scores the ${E} experts for each token and picks the best ${K}.` : 'Picks the experts for each token.'
  if (leaf === 'shared_expert_gate') return 'Decides how much the shared expert counts for each token.'
  if (/^shared_experts?$/.test(leaf)) return 'A small MLP that every token goes through, next to the experts picked for it.'
  if (kind === 'moe') {
    if (!E || !K) return 'A set of small MLPs (experts); each token goes through only a few of them.'
    if (leaf === 'experts') return `The experts: ${E} small MLPs. Each token goes through ${K} of them.`
    const shared = kids.some((k) => /^shared_expert/.test(leafOf(k.id)))
    return `Works on each token by itself. In place of one big MLP there are ${E} small ones (experts), and each token goes through ${K}${shared ? ', plus one that all tokens share' : ''}. The rest sit out.`
  }

  // ---- the feed-forward part and its steps
  if (isMlp(node) && kids.length) {
    const inner = Math.max(0, ...kids.map((k) => last(index.traceByNode.get(k.id)?.outputs) ?? 0))
    const how = !wide.in || inner <= wide.in ? '' // BERT keeps the narrowing step outside this box
      : ` It widens ${fmtInt(wide.in)} numbers to ${fmtInt(inner)}${wide.out === wide.in ? ', bends them, and narrows them back' : ' and bends them'}.`
    return `Works on each ${one} by itself, without looking at the others.${how}`
  }
  if (inMlp || (!inAttention && /(^|\.)(fc[12]|(intermediate|output)\.dense)$/.test(id))) {
    const from = wide.in && wide.out && wide.in !== wide.out ? ` from ${fmtInt(wide.in)} numbers to ${fmtInt(wide.out)}` : ''
    if (/^(gate_proj|wi_0)$/.test(leaf)) return 'Decides, number by number, how much of the widened signal gets through.'
    if (/^(up_proj|fc1|c_fc|lin1|wi|wi_1|linear_fc1)$/.test(leaf) || /intermediate\.dense$/.test(id)) return `Widens each ${one}${from}, to give the next step more to work with.`
    if (/^(down_proj|fc2|c_proj|lin2|wo|linear_fc2)$/.test(leaf) || (!inAttention && /output\.dense$/.test(id))) return `Narrows each ${one} back${from}.`
  }

  // ---- into numbers, and back out
  if (/^(patch_embed|patch_embeddings)$/.test(leaf) || (kind === 'conv' && vision)) {
    const p = num(vc, 'patch_size') ?? num(doc.config, 'patch_size')
    return `Cuts the image into ${p ? `patches of ${p}×${p} pixels` : 'patches'} and turns each one into numbers.`
  }
  if (kind === 'conv' && isSpeech(doc)) return 'Slides a small window along the recording and turns each stretch of sound into numbers.'
  if (kind === 'embedding') {
    if (kids.some((k) => /pos/.test(leafOf(k.id))) || (kids.length && leaf === 'embeddings')) return vision ? 'Turns the image into patches the model can work with, and marks where each one sits.' : 'Turns each token into numbers: what it is, and where it stands.'
    if (leaf === 'relative_attention_bias') return 'Tells attention how far apart two tokens are.'
    if (/^(wpe|pos_embed|position_embeddings|embed_positions)$/.test(leaf)) return vision ? 'Marks where in the image each patch sits.' : `Marks where each ${one} stands${table ? `: one row for each of ${fmtInt(table[0])} positions` : ''}.`
    if (leaf === 'token_type_embeddings') return 'Marks which of two texts a token belongs to.'
    if (table && /^(embed_tokens|wte|word_embeddings|shared|tok_embeddings|embed_text_tokens)$/.test(leaf)) return `Turns each token into ${fmtInt(table[1])} numbers by looking up its row in a table of ${fmtInt(table[0])}.`
    if (/ngram/i.test(leaf) && table) return `Looks up the last few tokens as a group, in a table of ${fmtInt(table[0])} rows. Only the rows it needs are read.`
    if (table && !kids.length && /Embedding/.test(cls)) return `Looks up rows of ${fmtInt(table[1])} numbers in a table of ${fmtInt(table[0])}.`
  }
  if (kind === 'head' || (above((n) => n.kind === 'head') && leaf === 'decoder') || leaf === 'vocab_projector' || (node.parent === root && leaf === 'proj_out')) {
    const vocab = num(c, 'vocab_size')
    if (vocab && (/^(lm_head|embed_out|output|cls|predictions|decoder|vocab_projector|proj_out)$/.test(leaf) || wide.out === vocab))
      return !part && (generates(doc) || encDec(doc)) ? `Turns the final numbers into a score for each of the ${fmtInt(vocab)} tokens that could come next.`
        : doc.fidelity === 'weights' ? 'Turns the final numbers into a score for each token of the vocabulary.' : `Scores all ${fmtInt(vocab)} tokens of the vocabulary for each position in the text.`
    if (/^(classifier|score)$/.test(leaf)) return `Turns the final numbers into a score for each of the ${wide.out ? `${fmtInt(wide.out)} ` : ''}answers the model can give.`
  }

  // ---- norms and curves
  if (kind === 'norm' && !kids.length) {
    const side = /^(q_|norm_q|query)/.test(leaf) && inAttention ? 'queries' : /^(k_|norm_k|key)/.test(leaf) && inAttention ? 'keys' : null
    return side ? `Keeps the ${side} at a steady scale, so attention stays balanced.` : `Brings each ${one}’s numbers back to a steady scale, so that many layers can be stacked.`
  }
  if (!kids.length && /SiLU|GELU|ReLU|Tanh|Swish|Softplus|Activation/i.test(cls)) return `Bends every number along a simple curve.${inMlp && leaf !== 'score_fn' ? ' Without it, the matrices on either side would act as one.' : ''}`

  // ---- boxes
  if (/SelfOutput$/.test(cls)) return 'The last steps of attention: puts what the heads found back together, at a steady scale.'
  if (/Output$/.test(cls) && kids.some((k) => leafOf(k.id) === 'dense')) return `The last steps of the MLP: narrows each ${one} back, at a steady scale.`
  if (/^(merger|multi_modal_projector|mm_projector)$/.test(leaf)) return 'Turns what was seen in the image into tokens the language model can read.'
  if (/^(visual|vision_tower|vision_model)$/.test(leaf)) return 'Reads the image: cuts it into patches, lets them look at each other, and passes on what it saw.'
  if (kids.length && node.parent != null && layerOf(node, index)?.id === id) {
    const attn = has(node, (n) => n.kind === 'attention')
    const summary = has(node, isLinearAttn)
    if (attn || summary) {
      const first = attn ? `first ${looks} (attention)` : 'is first added to a running summary of the text so far'
      const cross = has(node, (n) => /cross_?attention|EncDecAttention|encoder_attn/i.test(`${leafOf(n.id)} ${n.cls}`)) ? ', then at what the encoder read' : ''
      // NemotronH: a layer whose only other part is a norm does nothing else
      if (kids.every((k) => k.kind === 'norm' || k.kind === 'attention' || isLinearAttn(k)))
        return attn ? `One layer, with one job: each ${one} ${looks} (attention).` : `One layer, with one job: it adds each ${one} to a running summary of the text so far.`
      const then = has(node, (n) => n.kind === 'moe') ? 'is sent to a few experts' : 'is worked on by itself (MLP)'
      return `One layer. Each ${one} ${first}${cross}, then ${then}.`
    }
    if (kids.some((k) => k.kind === 'moe')) return `One layer, with one job: each ${one} is sent to a few experts.`
  }
  if (index.repeatsByParent.has(id)) {
    if (leaf === 'experts') return 'The experts: small MLPs. Each token goes through only a few of them.'
    if (kids.some((k) => has(k, (n) => n.kind === 'attention' || isLinearAttn(n)))) return stack(id)
  }
  const inner = kids.find((k) => index.repeatsByParent.has(k.id))
  if (encDec(doc) && leaf === 'encoder' && kids.length) return `Reads the whole ${isSpeech(doc) ? 'recording' : 'text'} at once, for the decoder to look at.`
  if (encDec(doc) && leaf === 'decoder' && kids.length) return 'Writes the answer one token at a time, looking back at what the encoder read.'
  if (leaf === 'language_model' && kids.length) return 'The language model: text and everything turned into tokens come together here.'
  if (!part && kids.length && node.parent === '' && (index.children.get('') ?? []).length > 1 && has(node, (n) => index.repeatsByParent.has(n.id))) return 'The body of the model: everything between what goes in and the final scores.'
  if (kids.length === 1 && inner && has(inner, (n) => n.kind === 'attention')) return stack(inner.id)
  if (kind === 'linear' && !kids.length && wide.in && wide.out) return `Multiplies ${part && part.role !== 'reads' ? 'its' : `each ${one}’s`} numbers by a learned matrix: ${fmtInt(wide.in)} in, ${fmtInt(wide.out)} out.`
  return null
}

/** How often it occurs, and what that adds up to: one attention block is a
 *  rounding error, the same block in every layer is a quarter of the model. */
function place(node: GNode, doc: GraphDoc, index: GraphIndex): string | null {
  const layer = layerOf(node, index)
  if (!layer || layer.parent == null) return null
  const rel = node.id.slice(layer.id.length)
  let same = 0
  let total = 0
  for (const k of index.children.get(layer.parent) ?? []) {
    const n = index.repeatByRep.get(k.id)?.count ?? 1
    total += n
    const twin = index.byId.get(k.id + rel)
    if (twin && twin.cls === node.cls && twin.params === node.params) same += n
  }
  // a stack inside the layer (a list of experts) multiplies again
  let inner = 1
  for (let n: GNode | undefined = node; n && n.id !== layer.id; n = n.parent != null ? index.byId.get(n.parent) : undefined) inner *= index.repeatByRep.get(n.id)?.count ?? 1
  if (same * inner < 2) return null
  const layers = VISION.test(node.id) ? 'vision layers' : encDec(doc) ? `${inEncoder(node.id) ? 'encoder' : 'decoder'} layers` : 'layers'
  const share = node.params > 0 && doc.params_total > 0 ? node.params * same * inner / doc.params_total : 0
  const sum = share >= 0.001 ? ` Together they hold ${fmtPct(node.params * same * inner, doc.params_total)} of the model’s parameters.` : ''
  if (node.id === layer.id) return `${same === total ? `All ${total} ${layers} are` : `${same} of the ${total} ${layers} are`} like this.${sum}`
  if (inner > 1) return `There are ${fmtInt(same * inner)} of these.${sum}`
  return `${same === total ? `Each of the ${total}` : `${same} of the ${total}`} ${layers} ${same === total ? 'has' : 'have'} one.${sum}`
}

export interface Description {
  what: string | null
  place: string | null
  /** the code isn't there: this goes by the names of the tensors alone */
  byName: boolean
}

export function describe(node: GNode, doc: GraphDoc, index: GraphIndex): Description {
  return { what: what(node, doc, index), place: place(node, doc, index), byName: doc.fidelity === 'weights' }
}
