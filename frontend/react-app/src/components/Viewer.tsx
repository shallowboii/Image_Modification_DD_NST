import { useState, type DragEvent, type ReactNode } from 'react'
import { pickImage } from '../util'

export type ViewTab = 'content' | 'style' | 'result'

const TABS: { id: ViewTab; key: string }[] = [
  { id: 'content', key: '1' },
  { id: 'style', key: '2' },
  { id: 'result', key: '3' },
]

function emptyText(view: ViewTab, fallbackStyle: string | null): string {
  switch (view) {
    case 'content':
      return 'Drop an image here, or press o to choose the content image.'
    case 'style':
      return fallbackStyle
        ? `No style image chosen. The preset's own style, ${fallbackStyle}, will be used.`
        : 'No style image chosen.'
    case 'result':
      return 'No result yet. Press Generate to make one.'
  }
}

interface Props {
  view: ViewTab
  onViewChange: (v: ViewTab) => void
  sources: Record<ViewTab, string | null>
  fallbackStyle: string | null
  onDropContent: (file: File) => void
  /** The status line under the image. */
  children: ReactNode
}

export default function Viewer({ view, onViewChange, sources, fallbackStyle, onDropContent, children }: Props) {
  const [dragOver, setDragOver] = useState(false)
  const src = sources[view]

  const onDragOver = (e: DragEvent) => {
    e.preventDefault()
    setDragOver(true)
  }
  const onDragLeave = (e: DragEvent) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragOver(false)
  }
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = pickImage(e.dataTransfer.files)
    if (f) onDropContent(f)
  }

  return (
    <section
      className="pane pane-view"
      aria-labelledby="view-title"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <h2 className="pane-title" id="view-title">view</h2>

      <div className="tabs">
        {TABS.map(t => (
          <button
            key={t.id}
            type="button"
            className="tab"
            aria-pressed={view === t.id}
            aria-keyshortcuts={t.key}
            onClick={() => onViewChange(t.id)}
          >
            <span className="tab-key" aria-hidden="true">{t.key}</span>
            {t.id}
          </button>
        ))}
      </div>

      <div className="view-stage">
        {src
          ? <img src={src} alt={`${view} image`} />
          : <p className="view-empty">{emptyText(view, fallbackStyle)}</p>}
        {dragOver && <div className="drop-hint">Drop to use as the content image</div>}
      </div>

      {children}
    </section>
  )
}
