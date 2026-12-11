import { useEffect, useId, useRef, useState, type ReactNode } from 'react'

interface Props {
  /** Accessible name of the button, e.g. "About cycles". */
  label: string
  children: ReactNode
}

/** Time the pointer has to travel from the button onto the open tip. */
const HIDE_DELAY_MS = 200

/**
 * "(i)" button that explains a setting. Opens on hover, keyboard focus or tap;
 * Escape closes it. The tip is positioned by the nearest positioned ancestor
 * (.param-row), so it spans the whole row instead of only the button.
 */
export default function InfoTip({ label, children }: Props) {
  const [open, setOpen] = useState(false)
  const tipId = useId()
  const hideTimer = useRef<number | undefined>(undefined)

  function show() {
    window.clearTimeout(hideTimer.current)
    setOpen(true)
  }

  function hideSoon() {
    window.clearTimeout(hideTimer.current)
    hideTimer.current = window.setTimeout(() => setOpen(false), HIDE_DELAY_MS)
  }

  // Escape closes the tip from anywhere, while it is open.
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open])

  // Don't leave a timer running after the row is gone.
  useEffect(() => () => window.clearTimeout(hideTimer.current), [])

  return (
    <div className="infotip" onMouseEnter={show} onMouseLeave={hideSoon}>
      <button
        type="button"
        className="info-btn"
        aria-label={label}
        aria-describedby={tipId}
        data-open={open || undefined}
        onFocus={show}
        onBlur={hideSoon}
        onClick={show}
      >
        (i)
      </button>
      {/* Always rendered: aria-describedby can still read a hidden element, so a
          screen reader announces the text when the button gets focus. */}
      <div role="tooltip" id={tipId} className="infotip-body" hidden={!open}>
        {children}
      </div>
    </div>
  )
}
