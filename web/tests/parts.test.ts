import { describe, expect, it } from 'vitest'
import { gunzipSync } from 'node:zlib'
import { readFileSync } from 'node:fs'
import { buildIndex, type GraphDoc } from '../src/types'
import { canRun, explain } from '../src/analytics/answer'
import { computeCosts, DEFAULT_ASSUMPTIONS, lensesFor } from '../src/analytics/cost'
import { describe as say } from '../src/analytics/describe'
import { GPU_PRESETS } from '../src/analytics/plan'
import { buildFlowScript } from '../src/flow/beats'
import { align, settings } from '../src/compare/align'
import { caption } from '../src/flow/captions'
import { defaultExpanded } from '../src/store'

const open = (name: string) => {
  const doc: GraphDoc = JSON.parse(gunzipSync(readFileSync(new URL(`./fixtures/${name}.graph.json.gz`, import.meta.url))).toString())
  const index = buildIndex(doc)
  return {
    doc, index,
    at: (id: string) => say(index.byId.get(id)!, doc, index).what,
    story: () => explain(doc, index, computeCosts(doc, index, DEFAULT_ASSUMPTIONS)).join(' '),
  }
}
const hw = (name: string) => ({ name, mem: GPU_PRESETS.find(([n]) => n === name)![1], headroom: 0.1 })
const pipe = open('qwen-image-2.1')
const file = open('qwen-image-2.1-gguf')
const sdxl = open('sdxl')
const wan = open('wan2.2-t2v-a14b')

describe('a generator in words', () => {
  it('tells the whole way from prompt to pixels, and nothing about tokens', () => {
    const s = pipe.story()
    expect(s).toContain('A text encoder reads the prompt')
    expect(s).toContain('starts from pure noise and takes a little of it away at a time')
    expect(s).toContain('turns that into full-size pixels')
    expect(s).toContain('7.12B of the 16.22B parameters and runs again for every step')
    for (const g of [pipe, file, sdxl, wan]) expect(g.story()).not.toMatch(/token|context/)
  })
  it('knows a U-Net, two encoders, two transformers that take turns, and a video', () => {
    expect(sdxl.story()).toContain('Two text encoders read the prompt')
    expect(sdxl.story()).toContain('A U-Net starts from pure noise')
    expect(wan.story()).toContain('two transformers take turns')
    expect(wan.story()).toContain('small version of the video')
    expect(wan.at('transformer_2')).toContain('The second of 2 that take turns')
  })
  it('a file with one part says so, and what else it takes', () => {
    expect(file.story()).toContain('one part of a picture generator')
    expect(file.story()).toContain('needs a text encoder')
  })
  it('says how the words get to the picture, by how this model does it', () => {
    // one stream of patches and words
    expect(file.at('transformer_blocks.0.attn')).toContain('Every patch and every word of the prompt look at each other')
    // two attentions: among patches, then at the words
    expect(wan.at('transformer.blocks.0.attn1')).toContain('Each patch looks at all the others')
    expect(wan.at('transformer.blocks.0.attn2')).toContain('look at the words of the prompt')
    expect(wan.at('transformer.blocks.0')).toContain('then at the words of the prompt (attention), then is worked on by itself')
  })
  it('describes a text encoder as the language model it is', () => {
    const attn = pipe.doc.nodes.find((n) => n.id.startsWith('text_encoder.model.language_model.') && n.kind === 'attention')!
    expect(pipe.at(attn.id)).toContain('Each token looks back at the ones before it')
    const t5 = wan.doc.nodes.find((n) => n.id.startsWith('text_encoder.') && n.kind === 'attention')!
    expect(wan.at(t5.id)).toContain('Each token looks at all the others')
    const seen = pipe.doc.nodes.find((n) => n.id.includes('.visual.') && n.kind === 'attention')!
    expect(pipe.at(seen.id)).toContain('Each patch looks at all the others')
  })
  it('has something to say about every part on the first screen', () => {
    for (const g of [pipe, sdxl, wan]) for (const k of g.index.children.get('')!) expect(g.at(k.id)).toBeTruthy()
  })
})

describe('the first view and the replay', () => {
  it('opens the part that draws, down to one layer, and leaves the encoders closed', () => {
    const on = defaultExpanded(pipe.index, pipe.doc, true)
    expect([...on]).toEqual(['', 'transformer', 'transformer.transformer_blocks', 'transformer.transformer_blocks.0'])
    expect([...defaultExpanded(file.index, file.doc, true)]).toEqual(['', 'transformer_blocks', 'transformer_blocks.0'])
  })
  it('visits every part in order, in about a minute at most', () => {
    for (const g of [pipe, file, sdxl, wan]) {
      const s = buildFlowScript(g.doc, g.index, defaultExpanded(g.index, g.doc, true))
      expect(s.total).toBeGreaterThan(15)
      expect(s.total).toBeLessThan(60)
      const parts = [...new Set(s.beats.map((b) => b.node.split('.')[0]))]
      if (g.doc.parts!.length > 1) expect(parts).toEqual(g.doc.parts!.map((p) => p.name))
      // a decoder's stages are not layers to count
      expect(s.beats.filter((b) => b.node === 'vae' && b.again)).toHaveLength(0)
    }
  })
  it('reads out a sentence at each stop', () => {
    const s = buildFlowScript(pipe.doc, pipe.index, defaultExpanded(pipe.index, pipe.doc, true))
    const said = s.beats.filter((b) => !b.passing && !b.again).map((b) => caption(pipe.index.byId.get(b.node)!, pipe.doc, pipe.index, b))
    expect(said.every(Boolean)).toBe(true)
    expect(said[0]).toContain('Reads the prompt')
    expect(said.at(-1)).toContain('full-size picture')
  })
})

describe('what a generator takes to run', () => {
  it('is weights: no KV cache, and nothing that grows with a context', () => {
    const at = (T: number) => computeCosts(sdxl.doc, sdxl.index, { ...DEFAULT_ASSUMPTIONS, T }).root
    expect(at(7).kvPerToken).toBe(0)
    expect(at(4096)).toEqual(at(7))
    expect(lensesFor(sdxl.doc).map((l) => l.id)).toEqual(['vram', 'params'])
  })
  it('counts the bytes in the file', () => {
    // the GGUF holds 13.3 GB
    expect(computeCosts(file.doc, file.index, DEFAULT_ASSUMPTIONS).root.paramBytes / 2 ** 30).toBeCloseTo(13.3, 1)
  })
  it('says when it fits one part at a time', () => {
    const a = canRun(pipe.doc, pipe.index, hw('RTX 4090 24GB'))
    expect(a.one?.weights).toBe('int8')
    expect(a.turns).toEqual({ weights: 'stored', part: 'text_encoder', gb: 19 })
    expect(a.tokensPerSec).toBeNull()
    // a Mac has one memory for everything: taking turns gains nothing
    expect(canRun(pipe.doc, pipe.index, { name: 'Mac 24GB', mem: 16, headroom: 0.1 }).turns).toBeNull()
    // and when it all fits there is nothing to add
    expect(canRun(sdxl.doc, sdxl.index, hw('RTX 4090 24GB')).turns).toBeNull()
  })
})

describe('two generators side by side', () => {
  it('are compared by the settings of the part that draws', () => {
    const al = align(sdxl.doc, sdxl.index, wan.doc, wan.index)
    const fields = al.configDiff.map((c) => c.field)
    expect(fields).toContain('cross_attention_dim')
    expect(fields).toContain('num_layers')
    expect(fields.some((f) => f.startsWith('_') || f === 'transformers_version')).toBe(false)
    expect(settings(wan.doc).num_layers).toBe(40)
    expect(align(sdxl.doc, sdxl.index, sdxl.doc, sdxl.index).configDiff).toEqual([])
  })
})
