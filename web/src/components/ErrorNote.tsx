import { useEffect, useRef, useState, type ReactNode } from 'react'

/** How long a message stays when there is a map behind it to go back to. */
export const ERROR_STAYS_MS = 12_000

/** Something went wrong, said on top of whatever was there. It can always be
 *  closed (×, Esc). With `fades`, it also leaves by itself, but not while
 *  someone is reading it with the mouse or keyboard on it, nor in a tab
 *  nobody is looking at. */
export function ErrorNote({ title, text, onClose, fades = false, children }: {
  title: string; text: string; onClose: () => void; fades?: boolean; children?: ReactNode
}) {
  const [held, setHeld] = useState(false)
  const close = useRef(onClose)
  close.current = onClose

  useEffect(() => {
    if (!fades || held) return
    let t = 0
    const start = () => {
      clearTimeout(t)
      if (!document.hidden) t = window.setTimeout(() => close.current(), ERROR_STAYS_MS)
    }
    start()
    document.addEventListener('visibilitychange', start)
    return () => {
      clearTimeout(t)
      document.removeEventListener('visibilitychange', start)
    }
  }, [fades, held, text])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close.current()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <div
      className="mm-error" role="alert"
      onMouseEnter={() => setHeld(true)} onMouseLeave={() => setHeld(false)}
      onFocus={() => setHeld(true)} onBlur={() => setHeld(false)}
    >
      <button className="mm-error-close" aria-label="Close this message" title="Close (Esc)" onClick={onClose}>×</button>
      <strong>{title}</strong>
      <p>{text}</p>
      {children}
    </div>
  )
}
