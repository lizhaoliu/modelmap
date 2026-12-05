import { BaseEdge, Position, getBezierPath, useInternalNode, type EdgeProps } from '@xyflow/react'
import type { MMData } from './layout'

/** Edge whose endpoints come from node geometry (position + explicit size)
 *  rather than DOM-measured handle bounds. Renders like the default bezier,
 *  but never depends on layout measurement timing or CSS transforms — our
 *  nodes have known sizes and fixed handle sides, so geometry is exact. */
export function MMEdge({ id, source, target, markerEnd, style }: EdgeProps) {
  const s = useInternalNode(source)
  const t = useInternalNode(target)
  if (!s || !t) return null
  const dir = (s.data as MMData).dir
  const sp = s.internals.positionAbsolute
  const tp = t.internals.positionAbsolute
  const sw = s.width ?? s.measured?.width ?? 0
  const sh = s.height ?? s.measured?.height ?? 0
  const tw = t.width ?? t.measured?.width ?? 0
  const th = t.height ?? t.measured?.height ?? 0

  // A long chain is folded into rows (or columns) by the layout; the edge
  // that carries it from the end of one line to the start of the next runs
  // against the reading direction. Drawn side-to-side like the others it
  // sweeps back across its own row, so that one edge leaves and enters on the
  // perpendicular sides instead — a clean step to the next line.
  const wraps = isWrap({ x: sp.x, y: sp.y, w: sw, h: sh }, { x: tp.x, y: tp.y, w: tw, h: th }, dir)
  const vertical = (dir === 'v') !== wraps
  const geo = vertical
    ? {
        sourceX: sp.x + sw / 2, sourceY: sp.y + sh, sourcePosition: Position.Bottom,
        targetX: tp.x + tw / 2, targetY: tp.y, targetPosition: Position.Top,
      }
    : {
        sourceX: sp.x + sw, sourceY: sp.y + sh / 2, sourcePosition: Position.Right,
        targetX: tp.x, targetY: tp.y + th / 2, targetPosition: Position.Left,
      }
  const [path] = getBezierPath(geo)
  return <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} />
}

/** True for the edge that carries a wrapped chain to its next row (in a
 *  left-to-right container: the target starts left of where the source ends,
 *  and lower) or next column (top-to-bottom: above, and further right). */
export function isWrap(
  s: { x: number; y: number; w: number; h: number },
  t: { x: number; y: number; w: number; h: number },
  dir: 'h' | 'v',
): boolean {
  return dir === 'h' ? t.x < s.x + s.w && t.y >= s.y + s.h : t.y < s.y + s.h && t.x >= s.x + s.w
}

export const edgeTypes = { mm: MMEdge }
