import type { GNode, GraphDoc, GraphIndex } from '../types'
import type { Beat } from './beats'
import { describe } from '../analytics/describe'
import { drawn } from '../analytics/parts'

/** Parts the pulse runs through without a stop: they keep the numbers in
 *  order, they are not where the model does its work. Paused on one, the
 *  replay still says what it is. */
export function isPassing(node: GNode, doc: GraphDoc, index: GraphIndex): boolean {
  return (
    (drawn(doc) && !node.params && /Rope|PosEmbed|Timesteps/.test(node.cls)) ||
    node.kind === 'norm' || /rotary|dropout|identity|activation/i.test(node.cls) || /^rotary/.test(node.id.split('.').pop() ?? '') ||
    sentence(node, doc, index) == null
  )
}

const first = (text: string) => /^.*?[.](?=\s+[A-Z]|$)/.exec(text)?.[0] ?? text

/** What the layers of a stack do, by how many do it: the designs of a mixed
 *  stack come in many small groups, so the biggest group is not the answer. */
function designs(stack: string, doc: GraphDoc, index: GraphIndex): { said: string; layers: number }[] {
  const tally = new Map<string, number>()
  for (const k of index.children.get(stack) ?? []) {
    const said = describe(k, doc, index).what
    if (said) tally.set(said, (tally.get(said) ?? 0) + (index.repeatByRep.get(k.id)?.count ?? 1))
  }
  return [...tally].map(([said, layers]) => ({ said: first(said.replace(/^One layer\. /, '')), layers })).sort((a, b) => b.layers - a.layers)
}

/** One sentence for a stop: the panel's own words (analytics/describe.ts),
 *  cut to what can be read while the pulse waits. */
function sentence(node: GNode, doc: GraphDoc, index: GraphIndex): string | null {
  // a closed stack says what one of its layers does; the count follows
  const kids = index.children.get(node.id) ?? []
  const stack = [node, ...(kids.length === 1 ? kids : [])].find((n) => n.kind !== 'moe' && index.repeatsByParent.has(n.id))
  if (stack) {
    const all = designs(stack.id, doc, index)
    const total = all.reduce((n, d) => n + d.layers, 0)
    if (all.length === 1) return all[0].said
    if (all.length > 1) return `In ${all[0].layers} of the ${total} layers, ${all[0].said[0].toLowerCase()}${all[0].said.slice(1)}`
  }
  const said = describe(node, doc, index).what
  if (!said) return null
  // the panel leads with what experts share with an MLP; the choice is the news
  const picked = node.kind === 'moe' && /(?:there are|The experts:) ([\d,]+) small.* goes through (\d+)/.exec(said)
  if (picked) return `Each token is sent to ${picked[2]} of ${picked[1]} small MLPs (experts). The rest sit out.`
  return first(said.replace(/^One layer\. /, ''))
}

/** What the replay says at a beat; null when there is nothing true to say. */
export function caption(node: GNode, doc: GraphDoc, index: GraphIndex, beat: Pick<Beat, 'again' | 'member'>): string | null {
  if (beat.again && beat.member) {
    const stack = index.repeatsByParent.has(node.id) ? node.id : index.children.get(node.id)?.find((k) => index.repeatsByParent.has(k.id))?.id
    return stack && designs(stack, doc, index).length > 1
      ? `Then on through the other layers, one after another: ${beat.member.count} in all.`
      : `Then the same again, layer after layer: ${beat.member.count} in all.`
  }
  return sentence(node, doc, index)
}
