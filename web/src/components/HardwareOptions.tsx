import { HARDWARE } from '../analytics/plan'

/** The <option>s of every hardware menu, grouped by what people own. */
export function HardwareOptions() {
  return (
    <>
      {HARDWARE.map((h) => (
        <optgroup key={h.group} label={h.group}>
          {h.items.map(([name]) => <option key={name} value={name}>{name}</option>)}
        </optgroup>
      ))}
    </>
  )
}
