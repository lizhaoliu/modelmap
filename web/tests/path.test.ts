import { describe, expect, it } from 'vitest'
import { gunzipSync } from 'node:zlib'
import { readFileSync } from 'node:fs'
import { buildIndex, type GNode, type GraphDoc } from '../src/types'
import { computeCosts } from '../src/analytics/cost'
import { explain } from '../src/analytics/answer'
import { describe as say } from '../src/analytics/describe'
import { defaultExpanded } from '../src/store'

const node = (id: string, kind: GNode['kind'], params = 10, weight?: number[], cls = '?'): GNode => ({
  id, kind, cls, parent: id.includes('.') ? id.slice(0, id.lastIndexOf('.')) : null, depth: id.split('.').length, order: 0, params, dtype: 'bf16',
  weight_shapes: weight ? { weight } : null,
} as GNode)
const doc = (nodes: GNode[], more: Partial<GraphDoc>): GraphDoc => ({
  schema_version: 5, model_id: 'o/new', revision: 'main', fidelity: 'weights', architecture: null, params_total: 100, config: {}, repeats: [], edges: [], trace: [], notes: [], nodes, ...more,
})
const read = (d: GraphDoc) => {
  const index = buildIndex(d)
  const rep = computeCosts(d, index, { T: 128, B: 1, dtypeLabel: 'bf16', bytes: 2 })
  return { index, said: explain(d, index, rep).join(' '), at: (id: string) => say(index.byId.get(id)!, d, index).what }
}

/** DeepSeek-V4.1-Flash in small: known by the names and shapes in its files */
const unknown = doc([
  node('embed', 'embedding', 50, [129280, 5120]), node('head', 'head', 50, [129280, 5120]), node('norm', 'norm', 1, [5120]),
  node('layers', 'container'), node('layers.0', 'module'), node('layers.0.attn', 'attention'), node('layers.1', 'module'), node('layers.1.attn', 'attention'),
  node('vision', 'container'), node('vision.blocks', 'container'), node('aligner', 'container'), node('mtp', 'container'), node('mtp.0', 'module'),
], {
  path: ['embed', 'layers', 'norm', 'head'],
  repeats: [{ parent: 'layers', representative: 'layers.1', count: 39, signature: 'x', members: [] }],
  edges: [['embed', 'layers'], ['layers', 'norm'], ['norm', 'head'], ['aligner', 'layers'], ['vision', 'aligner']].map(([src, dst]) => ({ src, dst, kind: 'flow' as const })),
})

describe('a model known by its files alone', () => {
  it('says the way through, and that the inside of a layer is not known', () => {
    const { said } = read(unknown)
    expect(said).toContain('Images are cut into pieces')
    expect(said).toContain('passes through 40 layers. It comes out as a score for each of the 129,280 tokens')
    expect(said).toContain('not how it works inside')
    expect(said).not.toMatch(/looks back|next token/) // which way it reads is not in the files
  })
  it('has a sentence for the parts on the way', () => {
    const { at } = read(unknown)
    expect(at('embed')).toContain('into 5,120 numbers by looking up its row in a table of 129,280')
    expect(at('head')).toContain('each of the 129,280 tokens')
    expect(at('layers')).toContain('The 40 layers, one after another')
  })
  it('opens on the way through, not on fifteen layers', () => {
    const d = { ...unknown }
    expect([...defaultExpanded(buildIndex(d), d)]).toEqual([''])
    const boxed = doc([node('model', 'container'), node('model.lm', 'container'), node('model.lm.layers', 'container'), node('model.lm.layers.0', 'module'), node('model.visual', 'container'), node('model.visual.a', 'module')], { path: ['model.lm.layers'] })
    expect([...defaultExpanded(buildIndex(boxed), boxed)].sort()).toEqual(['', 'model', 'model.lm'])
  })
  it('without a path it claims none', () => {
    const { said } = read({ ...unknown, path: [] })
    expect(said).toContain('not how they work together')
  })
})

describe('layers with one job each (NemotronH)', () => {
  const layer = (i: number, kind: GNode['kind'], cls: string) => [node(`model.layers.${i}`, 'container', 10, undefined, 'NemotronHBlock'), node(`model.layers.${i}.norm`, 'norm', 1), node(`model.layers.${i}.mixer`, kind, 9, undefined, cls)]
  const d = doc([
    { ...node('', 'container', 100), parent: null, depth: 0 }, { ...node('model', 'container'), parent: '' }, node('model.layers', 'container'),
    ...layer(0, 'container', 'NemotronHMamba2Mixer'), ...layer(1, 'moe', 'NemotronHMoE'), ...layer(5, 'attention', 'NemotronHAttention'),
  ], {
    fidelity: 'full', architecture: 'NemotronHForCausalLM', config: { vocab_size: 1000, n_routed_experts: 128, num_experts_per_tok: 6 },
    repeats: [[0, 23], [1, 23], [5, 6]].map(([i, count]) => ({ parent: 'model.layers', representative: `model.layers.${i}`, count, signature: `${i}`, members: [] })),
  })
  it('does not claim attention and an MLP in every layer', () => {
    const { said, at } = read(d)
    expect(said).toContain('passes through 52 layers')
    expect(said).toContain('Each layer does one thing. In 6, a token looks back at the ones before it (attention). 23 keep a running summary of the text instead, which keeps long texts cheap. In 23, a token is sent to 6 of 128 specialists (experts).')
    expect(said).not.toMatch(/In each layer a token first|worked on by itself/)
    expect(at('model.layers.0')).toBe('One layer, with one job: it adds each token to a running summary of the text so far.')
    expect(at('model.layers.1')).toBe('One layer, with one job: each token is sent to a few experts.')
    expect(at('model.layers.5')).toBe('One layer, with one job: each token looks back at the ones before it (attention).')
  })
  it('and leaves every other model its two steps', () => {
    for (const name of ['qwen3-8b', 'deepseek-v3.1', 'gpt2', 'mixtral-8x7b', 'qwen4-35b-a3b']) {
      const other: GraphDoc = JSON.parse(gunzipSync(readFileSync(new URL(`./fixtures/${name}.graph.json.gz`, import.meta.url))).toString())
      expect(read(other).said).toContain('In each layer a token first')
    }
  })
})
