import { deviceName, HARDWARE, presetGb } from '../analytics/plan'
import { usePlanStore } from '../analytics/planStore'

/** The one hardware menu: same list, same choice, wherever it is shown.
 *  Nothing is assumed until the visitor names what they have. */
export function HardwareSelect({ label }: { label: string }) {
  const s = usePlanStore((st) => st.s)
  const chosen = usePlanStore((st) => st.chosen)
  const pickGpu = usePlanStore((st) => st.pickGpu)
  const name = deviceName(s.gpuName, s.mem)
  const listed = presetGb(name) != null
  return (
    <select value={!chosen ? '' : listed ? name : 'custom'} onChange={(e) => pickGpu(e.target.value)} aria-label={label}>
      {!chosen && <option value="" disabled>pick your hardware…</option>}
      {chosen && !listed && <option value="custom" disabled>{s.mem} GB (custom)</option>}
      {HARDWARE.map((h) => (
        <optgroup key={h.group} label={h.group}>
          {h.items.map(([n]) => <option key={n} value={n}>{n}</option>)}
        </optgroup>
      ))}
    </select>
  )
}
