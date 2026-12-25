import { describe, expect, it } from 'vitest'
import { gunzipSync } from 'node:zlib'
import { readFileSync } from 'node:fs'
import { buildIndex, type GraphDoc } from '../src/types'
import { computeCosts, DEFAULT_ASSUMPTIONS } from '../src/analytics/cost'
import { canRun, explain, fmtContext, fmtSpeed, quantizedFit } from '../src/analytics/answer'
import { GPU_PRESETS } from '../src/analytics/plan'

const open = (name: string) => {
  const doc: GraphDoc = JSON.parse(gunzipSync(readFileSync(new URL(`./fixtures/${name}.graph.json.gz`, import.meta.url))).toString())
  const index = buildIndex(doc)
  return { doc, index, story: () => explain(doc, index, computeCosts(doc, index, DEFAULT_ASSUMPTIONS)).join(' ') }
}
const hw = (name: string) => ({ name, mem: GPU_PRESETS.find(([n]) => n === name)![1], headroom: 0.1 })

describe('how it works, in words', () => {
  it('a plain decoder: how many layers, and what happens in one', () => {
    const s = open('qwen3-8b').story()
    expect(s).toContain('36 layers of the same design')
    expect(s).toContain('looks back at the ones before it (attention), then is worked on by itself (MLP)')
    expect(s).not.toContain('experts')
  })
  it('a mixture of experts: which layers have them, and how little of it works at once', () => {
    const s = open('deepseek-v3.1').story()
    expect(s).toContain('8 of 256 specialists (experts) in 58 of the 61 layers')
    expect(s).toContain('about 38B work on any one token')
  })
  it('a model known only by its tensors claims nothing about how it works', () => {
    const { doc, index } = open('qwen3-8b')
    const s = explain({ ...doc, fidelity: 'weights' }, index, computeCosts(doc, index, DEFAULT_ASSUMPTIONS))
    expect(s).toHaveLength(1)
    expect(s[0]).toContain('not how they work together')
  })
})

describe('can I run it', () => {
  const { doc, index } = open('qwen3-8b')
  it('fits as published when it does, up to the context the model was made for', () => {
    const a = canRun(doc, index, hw('RTX 4090 24GB'))
    expect(a.one?.weights).toBe('stored')
    expect(fmtContext(a.one!.plan)).toBe('its full 40,960-token context')
    expect(fmtSpeed(a.tokensPerSec!)).toMatch(/^roughly \d+ tokens\/s$/)
  })
  it('falls back to the gentlest precision that fits', () => {
    const mac = canRun(doc, index, hw('Mac 16GB'))
    expect(mac.one?.weights).toBe('int8')
    expect(mac.tokensPerSec).toBeNull() // no bandwidth on file: say nothing rather than guess
    expect(canRun(doc, index, hw('8GB GPU')).one?.weights).toBe('int4')
  })
  it('counts GPUs when one is not enough, and names a bigger Mac instead of a pile of them', () => {
    const ds = open('deepseek-v3.1')
    const gpu = canRun(ds.doc, ds.index, hw('RTX 4090 24GB'))
    expect(gpu.one).toBeNull()
    expect(gpu.many.map((f) => `${f.count}x ${f.weights}`)).toEqual(['16x int4'])
    const mac = canRun(ds.doc, ds.index, hw('Mac 64GB'))
    expect(mac.many).toHaveLength(0)
    expect(mac.biggerMac?.name ?? null).toBe('Mac 512GB')
  })
  it('does not offer int4 to a checkpoint that is already 4-bit', () => {
    const small = { ...doc, nodes: doc.nodes.map((n) => ({ ...n, dtype: 'Q4_0' })) }
    const load = { T: 4096, B: 1, dtypeLabel: 'bf16', bytes: 2 }
    const tight = { name: '5GB GPU', mem: 5, headroom: 0.1 }
    expect(quantizedFit(small as GraphDoc, buildIndex(small as GraphDoc), tight, load)).toBeNull()
  })
})
