import { describe, expect, it } from 'vitest'
import { gunzipSync } from 'node:zlib'
import { readFileSync } from 'node:fs'
import { buildIndex, type GraphDoc } from '../src/types'
import { blockToOpen, defaultExpanded, mainStack } from '../src/store'
import { isPortrait } from '../src/graph/layout'
import { isWrap } from '../src/graph/edges'
import { buildFlowScript } from '../src/flow/beats'
import { caption } from '../src/flow/captions'

const load = (name: string): GraphDoc =>
  JSON.parse(gunzipSync(readFileSync(new URL(`./fixtures/${name}.graph.json.gz`, import.meta.url))).toString())
const first = (name: string, openBlock: boolean) => {
  const doc = load(name)
  const index = buildIndex(doc)
  return { doc, index, expanded: defaultExpanded(index, doc, openBlock) }
}
const visible = (index: ReturnType<typeof buildIndex>, expanded: Set<string>) => {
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

describe('first view', () => {
  it('a uniform LLM opens onto one decoder block', () => {
    const { index, expanded } = first('qwen3-8b', true)
    expect(mainStack(index, defaultExpanded(index, load('qwen3-8b')))).toBe('model.layers')
    expect(expanded.has('model.layers')).toBe(true)
    expect(expanded.has('model.layers.0')).toBe(true)
    // the block's own parts are on screen without a click…
    const inside = (index.children.get('model.layers.0') ?? []).map((c) => c.id)
    expect(inside).toContain('model.layers.0.self_attn')
    expect(inside).toContain('model.layers.0.mlp')
    // …and the view is still a glance, not a wall
    expect(visible(index, expanded)).toBeLessThan(20)
  })

  it('compare panes, phones and embeds keep the compact view', () => {
    const { expanded } = first('qwen3-8b', false)
    expect(expanded.has('model.layers')).toBe(false)
  })

  it('a two-design stack opens its dominant design only', () => {
    // DeepSeek-V3.1: 3 dense blocks + 58 MoE blocks
    const { index, expanded } = first('deepseek-v3.1', true)
    const block = blockToOpen(index, defaultExpanded(index, load('deepseek-v3.1')))
    expect(block).not.toBeNull()
    const runs = index.repeatsByParent.get(block!.stack)!
    expect(runs.length).toBe(2)
    const dominant = runs.reduce((a, b) => (b.count > a.count ? b : a))
    expect(block!.representative).toBe(dominant.representative)
    const other = runs.find((r) => r !== dominant)!
    expect(expanded.has(dominant.representative)).toBe(true)
    expect(expanded.has(other.representative)).toBe(false)
    expect(visible(index, expanded)).toBeLessThan(24)
  })

  it('a VLM opens the language model’s block, not the vision tower’s', () => {
    const { index, expanded } = first('qwen2.5-vl-3b', true)
    const stack = mainStack(index, defaultExpanded(index, load('qwen2.5-vl-3b')))!
    expect(stack).toMatch(/language_model|^model\.layers/)
    const vision = [...index.repeatsByParent.keys()].find((id) => /visual|vision/.test(id))
    expect(vision).toBeTruthy()
    expect(index.byId.get(stack)!.params).toBeGreaterThan(index.byId.get(vision!)!.params)
    expect(expanded.has(stack)).toBe(true)
  })

  it('never opens a stack that would become a wall of designs', () => {
    // a synthetic interleaved model: one stack, five repeated designs
    const doc = load('qwen3-8b')
    const index = buildIndex(doc)
    const rep = index.repeatsByParent.get('model.layers')![0]
    index.repeatsByParent.set('model.layers', [rep, rep, rep, rep, rep])
    expect(blockToOpen(index, defaultExpanded(index, doc))).toBeNull()
    expect(defaultExpanded(index, doc, true).has('model.layers')).toBe(false)
  })
})

describe('layout orientation', () => {
  it('follows the canvas shape, with a band that prevents flip-flopping', () => {
    expect(isPortrait(1140, 850)).toBe(false) // desktop canvas beside the inspector
    expect(isPortrait(390, 750)).toBe(true) // phone
    expect(isPortrait(550, 660)).toBe(true) // one compare pane on a 1440 laptop
    // between the thresholds the current orientation is kept
    expect(isPortrait(700, 720, false)).toBe(false)
    expect(isPortrait(700, 720, true)).toBe(true)
    // an unmeasured canvas changes nothing
    expect(isPortrait(0, 0, true)).toBe(true)
    expect(isPortrait(0, 0, false)).toBe(false)
  })
})

describe('wrapped chains', () => {
  const box = (x: number, y: number) => ({ x, y, w: 180, h: 56 })
  it('only the row/column break counts as a wrap', () => {
    // left-to-right: next in row vs. first of the next row
    expect(isWrap(box(0, 0), box(220, 0), 'h')).toBe(false)
    expect(isWrap(box(440, 0), box(0, 110), 'h')).toBe(true)
    // a side input from above-left of its consumer is not a wrap
    expect(isWrap(box(0, 0), box(220, 80), 'h')).toBe(false)
    // top-to-bottom: next in column vs. top of the next column
    expect(isWrap(box(0, 0), box(0, 100), 'v')).toBe(false)
    expect(isWrap(box(0, 300), box(220, 0), 'v')).toBe(true)
  })
})

describe('replay over an opened block', () => {
  it('walks the block once at reading speed, then counts the remaining layers on the block itself', () => {
    const doc = load('qwen3-8b')
    const index = buildIndex(doc)
    const opened = buildFlowScript(doc, index, defaultExpanded(index, doc, true))
    const closed = buildFlowScript(doc, index, defaultExpanded(index, doc, false))

    // first pass: the block's own parts; the ones that do the work are stops
    const first = opened.beats.filter((b) => b.member?.ordinal === 1)
    expect(first.map((b) => b.node)).toEqual(
      expect.arrayContaining(['model.layers.0.self_attn', 'model.layers.0.mlp']),
    )
    expect(first.filter((b) => !b.passing).map((b) => b.node)).toEqual(['model.layers.0.self_attn', 'model.layers.0.mlp'])
    // later passes: one beat per layer, on the stack, which stays lit (nothing blinks)
    const later = opened.beats.filter((b) => (b.member?.ordinal ?? 0) > 1)
    expect(later).toHaveLength(35)
    expect(new Set(later.map((b) => b.node))).toEqual(new Set(['model.layers']))
    expect(later.every((b) => b.again)).toBe(true)
    expect(later[later.length - 1].member).toMatchObject({ ordinal: 36, count: 36 })
    // the whole replay stays near the design target, a little longer than the closed one
    expect(opened.total).toBeGreaterThan(closed.total)
    expect(opened.total).toBeLessThan(20)
    // a closed stack stops once to say what a layer does, then counts the rest
    const stack = closed.beats.filter((b) => b.member)
    expect(stack).toHaveLength(36)
    expect(stack.map((b) => Boolean(b.again))).toEqual([false, ...Array(35).fill(true)])
    expect(new Set(stack.map((b) => b.node))).toEqual(new Set(['model.layers']))
  })
})

describe('where the replay spends its time (§33)', () => {
  const play = (name: string, open = true) => {
    const doc = load(name)
    const index = buildIndex(doc)
    const script = buildFlowScript(doc, index, defaultExpanded(index, doc, open))
    const say = (b: (typeof script.beats)[number]) => caption(index.byId.get(b.node)!, doc, index, b)
    return { doc, index, script, say, stops: script.beats.filter((b) => !b.passing && !b.again) }
  }
  const time = (beats: { dur: number }[]) => beats.reduce((t, b) => t + b.dur, 0)

  it('goes to the parts that do the work, not to the repeats', () => {
    for (const name of ['gpt2', 'qwen3-8b', 'deepseek-v3.1', 'mixtral-8x7b', 'qwen2.5-vl-3b', 'qwen4-35b-a3b']) {
      const { script, stops } = play(name)
      expect(time(stops) / script.total, name).toBeGreaterThan(0.75)
      expect(script.total, name).toBeLessThan(32)
    }
  })
  it('gives every stop a sentence, and the time to read it', () => {
    for (const name of ['gpt2', 'qwen3-8b', 'deepseek-v3.1', 'qwen2.5-vl-3b', 'qwen4-35b-a3b'])
      for (const open of [true, false]) {
        const { stops, say } = play(name, open)
        for (const b of stops) {
          const words = say(b)!.split(' ').length
          expect(words / b.dur, `${name} ${b.node}`).toBeLessThan(5)
        }
        // nothing is explained twice
        expect(new Set(stops.map((b) => b.node)).size).toBe(stops.length)
      }
  })
  it('speaks the panel’s language', () => {
    const { stops, say } = play('deepseek-v3.1')
    const said = stops.map(say).join(' ')
    expect(said).toContain('looks back at the ones before it')
    expect(said).toContain('Each token is sent to 8 of 256 small MLPs (experts).')
    expect(said).not.toMatch(/logits|residual|position-wise|dim vectors/)
  })
  it('counts the designs of a mixed stack instead of quoting the biggest group', () => {
    const { script, stops, say } = play('qwen4-35b-a3b')
    const stack = stops.map(say).find((t) => /of the 40 layers/.test(t!))
    expect(stack).toMatch(/^In 30 of the 40 layers, each token is first added to a running summary/)
    // layers that differ are not "the same again"
    expect(script.beats.filter((b) => b.again && b.member?.count === 40).map(say).every((t) => /through the other layers/.test(t!))).toBe(true)
    expect(play('qwen3-8b').script.beats.filter((b) => b.again).map(play('qwen3-8b').say)[0]).toBe('Then the same again, layer after layer: 36 in all.')
  })
  it('numbers a layer by its place in the whole stack', () => {
    const { script } = play('deepseek-v3.1')
    const experts = script.beats.find((b) => b.node === 'model.layers.3.mlp')!
    expect(experts.member).toMatchObject({ ordinal: 4, count: 61 })
  })
})
