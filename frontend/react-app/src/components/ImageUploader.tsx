import { useState, type DragEvent, type RefObject } from 'react'
import { IMAGE_ACCEPT, formatBytes, pickImage, useImageSize } from '../util'

interface RowProps {
  label: string
  shortcut: string
  file: File | null
  preview: string
  emptyText: string
  inputRef: RefObject<HTMLInputElement | null>
  onChange: (file: File) => void
}

function FileRow({ label, shortcut, file, preview, emptyText, inputRef, onChange }: RowProps) {
  const size = useImageSize(preview)
  const [dragOver, setDragOver] = useState(false)

  const onDragOver = (e: DragEvent) => {
    e.preventDefault()
    setDragOver(true)
  }
  const onDragLeave = (e: DragEvent) => {
    // Moving onto a child element also fires dragleave; ignore that
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragOver(false)
  }
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = pickImage(e.dataTransfer.files)
    if (f) onChange(f)
  }

  return (
    <div
      className={`file-row${dragOver ? ' drag-over' : ''}`}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <span className="file-label">{label}</span>
      <span className="file-info">
        {file ? (
          <>
            <span className="file-name" title={file.name}>{file.name}</span>
            <span className="dim">
              {size ? `${size.w}×${size.h}, ` : ''}{formatBytes(file.size)}
            </span>
          </>
        ) : (
          <span className="dim">{emptyText}</span>
        )}
      </span>
      <button
        type="button"
        className="btn"
        aria-keyshortcuts={shortcut}
        aria-label={`${file ? 'Change' : 'Choose'} ${label} image`}
        onClick={() => inputRef.current?.click()}
      >
        {file ? 'change' : 'choose'}
      </button>
      <input
        ref={inputRef}
        type="file"
        accept={IMAGE_ACCEPT}
        hidden
        onChange={e => {
          const f = pickImage(e.target.files)
          if (f) onChange(f)
          e.target.value = '' // lets the same file be picked again
        }}
      />
    </div>
  )
}

interface Props {
  contentFile: File | null
  styleFile: File | null
  contentPreview: string
  stylePreview: string
  /** Style image the preset falls back to when none is uploaded, e.g. "kaleidoscope.jpg". */
  fallbackStyle: string | null
  onContentChange: (file: File) => void
  onStyleChange: (file: File) => void
  contentInputRef: RefObject<HTMLInputElement | null>
  styleInputRef: RefObject<HTMLInputElement | null>
}

export default function ImageUploader({
  contentFile, styleFile, contentPreview, stylePreview, fallbackStyle,
  onContentChange, onStyleChange, contentInputRef, styleInputRef,
}: Props) {
  return (
    <section className="pane" aria-labelledby="files-title">
      <h2 className="pane-title" id="files-title">files</h2>
      <div className="file-rows">
        <FileRow
          label="content"
          shortcut="o"
          file={contentFile}
          preview={contentPreview}
          emptyText="Required. Drop an image or choose one."
          inputRef={contentInputRef}
          onChange={onContentChange}
        />
        <FileRow
          label="style"
          shortcut="s"
          file={styleFile}
          preview={stylePreview}
          emptyText={fallbackStyle ? `Optional. Without one, ${fallbackStyle} is used.` : 'Optional.'}
          inputRef={styleInputRef}
          onChange={onStyleChange}
        />
      </div>
    </section>
  )
}
