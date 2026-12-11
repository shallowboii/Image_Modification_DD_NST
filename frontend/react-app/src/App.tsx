import { useState, useCallback, useEffect, useRef, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import './App.css'
import ImageUploader from './components/ImageUploader'
import ControlPanel from './components/ControlPanel'
import { CUSTOM_BASE_PRESET } from './customFields'
import type { CustomParams, Preset } from './types'
import ProgressViewer from './components/ProgressViewer'
import Viewer, { type ViewTab } from './components/Viewer'
import { describeError, formatClock } from './util'

type AppStatus = 'idle' | 'running' | 'done' | 'failed'

const DEFAULT_PARAMS: CustomParams = {
  cycles: '',
  lr: '',
  pyramid_size: '',
  pyramid_ratio: '',
  num_gradient_ascent_iterations: '',
  num_iterations_nst: '',
  style_weight: '',
  layer: '',
}

/** Shown in the key bar. Letter keys only work while no text field has focus. */
const SHORTCUTS: [string, string][] = [
  ['o', 'content image'],
  ['s', 'style image'],
  ['p', 'presets'],
  ['c', 'custom'],
  ['m', 'fixed/adaptive'],
  ['g', 'generate'],
  ['1 2 3', 'view'],
  ['esc', 'leave field'],
]

function isTextField(el: EventTarget | null): el is HTMLElement {
  if (el instanceof HTMLInputElement) return !['radio', 'checkbox', 'button', 'submit', 'file'].includes(el.type)
  return el instanceof HTMLTextAreaElement || (el instanceof HTMLElement && el.isContentEditable)
}

export default function App() {
  const [status, setStatus] = useState<AppStatus>('idle')
  const [modeTab, setModeTab] = useState<'preset' | 'custom'>('preset')
  const [contentFile, setContentFile] = useState<File | null>(null)
  const [styleFile, setStyleFile] = useState<File | null>(null)
  const [contentPreview, setContentPreview] = useState('')
  const [stylePreview, setStylePreview] = useState('')
  const [preset, setPreset] = useState('FAST')
  const [presets, setPresets] = useState<Preset[]>([])
  const [presetsError, setPresetsError] = useState<string | null>(null)
  const [pipelineMode, setPipelineMode] = useState<'fixed' | 'adaptive'>('fixed')
  const [customParams, setCustomParams] = useState<CustomParams>(DEFAULT_PARAMS)
  const [jobId, setJobId] = useState<number | null>(null)
  const [resultUrl, setResultUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<ViewTab>('content')
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const [finishedAt, setFinishedAt] = useState<number | null>(null)
  const contentInputRef = useRef<HTMLInputElement>(null)
  const styleInputRef = useRef<HTMLInputElement>(null)

  // The preset list comes from the backend (presets.json), not from a copy in the UI
  useEffect(() => {
    let cancelled = false
    fetch('/presets')
      .then(res => {
        if (!res.ok) throw new Error(`Server error ${res.status}`)
        return res.json() as Promise<Preset[]>
      })
      .then(list => {
        if (cancelled) return
        setPresets(list)
        // Keep the default selection only if that preset still exists
        setPreset(prev => (list.some(p => p.id === prev) || list.length === 0 ? prev : list[0].id))
      })
      .catch(() => {
        if (!cancelled) setPresetsError('Could not load presets. Start the backend, then reload this page.')
      })
    return () => { cancelled = true }
  }, [])

  const handleContentChange = useCallback((file: File) => {
    setContentFile(file)
    setContentPreview(prev => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(file)
    })
    setView('content')
  }, [])

  const handleStyleChange = useCallback((file: File) => {
    setStyleFile(file)
    setStylePreview(prev => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(file)
    })
    setView('style')
  }, [])

  const handleCustomChange = useCallback((field: keyof CustomParams, value: string) => {
    setCustomParams(prev => ({ ...prev, [field]: value }))
  }, [])

  const running = status === 'running'
  const canGenerate = contentFile !== null && !running

  const handleGenerate = async () => {
    if (!contentFile || running) return
    setError(null)
    setResultUrl(null)
    setJobId(null)
    setView(v => (v === 'result' ? 'content' : v))

    const form = new FormData()
    form.append('file', contentFile)
    if (styleFile) form.append('style', styleFile)

    if (modeTab === 'preset') {
      form.append('preset', preset)
    } else {
      for (const [key, val] of Object.entries(customParams)) {
        if (val !== '') form.append(key, val)
      }
    }
    // Always send pipeline mode regardless of which tab is active
    form.append('mode', pipelineMode)

    setStartedAt(Date.now())
    setFinishedAt(null)
    setStatus('running')

    let res: Response
    try {
      res = await fetch('/generate', { method: 'POST', body: form })
    } catch {
      setStatus('failed')
      setError('Could not reach the backend. Check that the server is running.')
      return
    }
    if (!res.ok) {
      setStatus('failed')
      setError(`The job was not accepted. ${await describeError(res)}`)
      return
    }
    const data: { job_id: number } = await res.json()
    setJobId(data.job_id)
  }

  const handleDone = useCallback((url: string) => {
    setResultUrl(url)
    setFinishedAt(Date.now())
    setStatus('done')
    setView('result')
  }, [])

  const handleError = useCallback((msg: string) => {
    setError(msg)
    setStatus('failed')
  }, [])

  const handleClear = () => {
    setStatus('idle')
    setResultUrl(null)
    setJobId(null)
    setError(null)
    setView('content')
  }

  // Keyboard shortcuts. Re-registered every render so the handler always sees current state.
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return
      if (isTextField(e.target)) {
        if (e.key === 'Escape') e.target.blur()
        return
      }
      switch (e.key) {
        case 'o': contentInputRef.current?.click(); break
        case 's': styleInputRef.current?.click(); break
        case 'p': {
          flushSync(() => setModeTab('preset'))
          const radios = document.querySelectorAll<HTMLInputElement>('input[name="preset"]')
          ;(Array.from(radios).find(r => r.checked) ?? radios[0])?.focus()
          break
        }
        case 'c':
          flushSync(() => setModeTab('custom'))
          document.getElementById('cycles')?.focus()
          break
        case 'm': setPipelineMode(m => (m === 'fixed' ? 'adaptive' : 'fixed')); break
        case 'g': if (canGenerate) void handleGenerate(); break
        case '1': setView('content'); break
        case '2': setView('style'); break
        case '3': setView('result'); break
        default: return
      }
      e.preventDefault()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  })

  // Style image used when none is uploaded: the chosen preset's, or the custom base preset's
  const activePreset = presets.find(p => p.id === (modeTab === 'preset' ? preset : CUSTOM_BASE_PRESET))
  const fallbackStyle = activePreset?.nst.style_path ?? null

  const backend = presetsError ? 'down' : presets.length > 0 ? 'up' : 'checking'
  const backendText = { down: 'unreachable', up: 'connected', checking: 'connecting…' }[backend]

  let statusLine: ReactNode
  if (running && jobId !== null && startedAt !== null) {
    statusLine = <ProgressViewer jobId={jobId} startedAt={startedAt} onDone={handleDone} onError={handleError} />
  } else if (running) {
    statusLine = (
      <div className="status-line">
        <span className="spinner" aria-hidden="true">*</span>
        <span role="status">Sending the images to the backend…</span>
      </div>
    )
  } else if (status === 'done' && resultUrl) {
    const took = startedAt !== null && finishedAt !== null ? Math.round((finishedAt - startedAt) / 1000) : null
    statusLine = (
      <div className="status-line">
        <span className="status-state ok">done</span>
        <span>job {jobId}{took !== null && <span className="dim">, took {formatClock(took)}</span>}</span>
        <span className="status-end">
          <a className="btn" href={resultUrl} download>download</a>
          <button type="button" className="btn" onClick={handleClear}>clear result</button>
        </span>
      </div>
    )
  } else if (status === 'failed') {
    statusLine = (
      <div className="status-line" role="alert">
        <span className="status-state err">failed</span>
        <span>{error}</span>
      </div>
    )
  } else {
    statusLine = (
      <div className="status-line">
        <span className="dim">
          {contentFile ? 'Ready. Pick a preset or custom values, then press Generate.' : 'Choose a content image to start.'}
        </span>
      </div>
    )
  }

  return (
    <div className="screen">
      <header className="titlebar">
        <h1>Dream Studio</h1>
        <span className="dim">deep dream and neural style transfer</span>
        <span className={`backend backend-${backend}`}>backend {backendText}</span>
      </header>

      <main className="workspace">
        <div className="sidebar">
          <ImageUploader
            contentFile={contentFile}
            styleFile={styleFile}
            contentPreview={contentPreview}
            stylePreview={stylePreview}
            fallbackStyle={fallbackStyle}
            onContentChange={handleContentChange}
            onStyleChange={handleStyleChange}
            contentInputRef={contentInputRef}
            styleInputRef={styleInputRef}
          />
          <ControlPanel
            presets={presets}
            presetsError={presetsError}
            modeTab={modeTab}
            onModeTabChange={setModeTab}
            preset={preset}
            onPresetChange={setPreset}
            pipelineMode={pipelineMode}
            onPipelineModeChange={setPipelineMode}
            customParams={customParams}
            onCustomChange={handleCustomChange}
            onGenerate={handleGenerate}
            canGenerate={canGenerate}
            running={running}
            hasContent={contentFile !== null}
          />
        </div>

        <Viewer
          view={view}
          onViewChange={setView}
          sources={{ content: contentPreview || null, style: stylePreview || null, result: resultUrl }}
          fallbackStyle={fallbackStyle}
          onDropContent={handleContentChange}
        >
          {statusLine}
        </Viewer>
      </main>

      <footer className="keybar" aria-label="Keyboard shortcuts">
        {SHORTCUTS.map(([key, label]) => (
          <span key={key}><kbd>{key}</kbd> {label}</span>
        ))}
      </footer>
    </div>
  )
}
