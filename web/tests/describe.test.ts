import { describe, expect, it } from 'vitest'
import { gunzipSync } from 'node:zlib'
import { readFileSync } from 'node:fs'
import { buildIndex, type GraphDoc } from '../src/types'
import { describe as say, sight } from '../src/analytics/describe'

const open = (name: string, patch: Partial<GraphDoc> = {}) => {
  const doc: GraphDoc = { ...JSON.parse(gunzipSync(readFileSync(new URL(`./fixtures/${name}.graph.json.gz`, import.meta.url))).toString()), ...patch }
  const index = buildIndex(doc)
  return { doc, index, at: (id: string) => say(index.byId.get(id)!, doc, index) }
}

describe('a module in words', () => {
  const qwen = open('qwen3-8b')
  it('says what attention does, how often it occurs, and what that adds up to', () => {
    const d = qwen.at('model.layers.0.self_attn')
    expect(d.what).toContain('looks back at the ones before it')
    expect(d.what).toContain('32 times side by side (heads)')
    // 36 × 41.9M of 8.19B, where one alone reads 0.5%
    expect(d.place).toBe('Each of the 36 layers has one. Together they hold 18% of the model’s parameters.')
  })
  it('takes its numbers from the shapes', () => {
    expect(qwen.at('model.layers.0.mlp').what).toContain('widens 4,096 numbers to 12,288, bends them, and narrows them back')
    expect(qwen.at('model.layers.0.mlp.down_proj').what).toBe('Narrows each token back from 12,288 numbers to 4,096.')
    expect(qwen.at('model.embed_tokens').what).toContain('table of 151,936')
    expect(qwen.at('lm_head').what).toContain('151,936 tokens that could come next')
  })
  it('gives query, key and value their roles, in one matrix or three', () => {
    expect(qwen.at('model.layers.0.self_attn.q_proj').what).toContain('looking for')
    expect(qwen.at('model.layers.0.self_attn.k_proj').what).toContain('found by')
    expect(open('gpt2').at('transformer.h.0.attn.c_attn').what).toContain('three things')
    // the same name means another thing inside the MLP
    expect(open('gpt2').at('transformer.h.0.attn.c_proj').what).toContain('heads')
    expect(open('gpt2').at('transformer.h.0.mlp.c_proj').what).toContain('Narrows')
  })
  it('counts only the layers that have the part', () => {
    const ds = open('deepseek-v3.1')
    expect(ds.at('model.layers.3.mlp').place).toContain('58 of the 61 layers have one')
    // both designs carry the same attention
    expect(ds.at('model.layers.3.self_attn').place).toContain('Each of the 61 layers has one')
    const q4 = open('qwen4-35b-a3b')
    const linear = q4.doc.nodes.find((n) => /DeltaNet/.test(n.cls))!
    expect(q4.at(linear.id).what).toContain('running summary')
    expect(q4.at(linear.id).place).toMatch(/^\d+ of the 40 layers have one/)
  })
  it('speaks of patches in the vision tower and tokens outside it', () => {
    const vl = open('qwen2.5-vl-3b')
    const see = vl.doc.nodes.find((n) => n.kind === 'attention' && n.id.includes('visual'))!
    expect(vl.at(see.id).what).toContain('Each patch looks at all the others')
    expect(vl.at(see.id).place).toContain('vision layers')
  })
  it('knows which models look back and which see everything', () => {
    const attn = qwen.index.byId.get('model.layers.0.self_attn')!
    expect(sight(attn, qwen.doc)).toBe('back')
    expect(sight(attn, { ...qwen.doc, architecture: 'BertForMaskedLM' })).toBe('all')
    expect(sight(attn, { ...qwen.doc, fidelity: 'weights' })).toBeNull()
  })
  it('owns up to going by names, and says nothing rather than guess', () => {
    const w = open('qwen3-8b', { fidelity: 'weights' })
    expect(w.at('model.layers.0.self_attn').byName).toBe(true)
    expect(w.at('model.layers.0.self_attn').what).not.toContain('before it')
    const odd = { ...qwen.index.byId.get('model.norm')!, kind: 'container' as const, cls: 'HyperConnection', id: 'model.layers.0.attn_hc' }
    expect(say(odd, qwen.doc, qwen.index).what).toBeNull()
  })
})
