import { CUSTOM_BASE_PRESET, CUSTOM_FIELDS } from '../customFields'
import type { CustomParams, Preset } from '../types'
import InfoTip from './InfoTip'

interface Props {
  presets: Preset[]
  presetsError: string | null
  modeTab: 'preset' | 'custom'
  onModeTabChange: (t: 'preset' | 'custom') => void
  preset: string
  onPresetChange: (p: string) => void
  pipelineMode: 'fixed' | 'adaptive'
  onPipelineModeChange: (m: 'fixed' | 'adaptive') => void
  customParams: CustomParams
  onCustomChange: (field: keyof CustomParams, value: string) => void
  onGenerate: () => void
  canGenerate: boolean
  running: boolean
  hasContent: boolean
}

export default function ControlPanel({
  presets, presetsError,
  modeTab, onModeTabChange,
  preset, onPresetChange,
  pipelineMode, onPipelineModeChange,
  customParams, onCustomChange,
  onGenerate, canGenerate, running, hasContent,
}: Props) {
  const base = presets.find(p => p.id === CUSTOM_BASE_PRESET)

  return (
    <form
      className="pane"
      aria-labelledby="settings-title"
      onSubmit={e => {
        e.preventDefault()
        if (canGenerate) onGenerate()
      }}
    >
      <h2 className="pane-title" id="settings-title">settings</h2>

      <div className="tabs">
        <button type="button" className="tab" aria-pressed={modeTab === 'preset'} aria-keyshortcuts="p" onClick={() => onModeTabChange('preset')}>
          preset
        </button>
        <button type="button" className="tab" aria-pressed={modeTab === 'custom'} aria-keyshortcuts="c" onClick={() => onModeTabChange('custom')}>
          custom
        </button>
      </div>

      {modeTab === 'preset' ? (
        <div className="preset-table" role="radiogroup" aria-label="Preset">
          <div className="preset-head" aria-hidden="true">
            <span>name</span>
            <span className="num">cycles</span>
            <span>look</span>
          </div>
          {presetsError && <p className="msg-err">{presetsError}</p>}
          {!presetsError && presets.length === 0 && <p className="dim">Loading presets…</p>}
          {presets.map(p => (
            <label key={p.id} className={`preset-row${preset === p.id ? ' selected' : ''}`}>
              <input
                type="radio"
                name="preset"
                value={p.id}
                checked={preset === p.id}
                onChange={() => onPresetChange(p.id)}
              />
              <span className="preset-name">{p.id}</span>
              <span className="num">{p.dd.cycles ?? '-'}</span>
              <span className="preset-desc">{p.description ?? ''}</span>
            </label>
          ))}
        </div>
      ) : (
        <div className="custom">
          <div className="param-form">
            {CUSTOM_FIELDS.map(({ key, label, type, from, help }) => {
              const fallback = base ? from(base) : undefined
              return (
                <div className="param-row" key={key}>
                  <div className="param-name">
                    <label htmlFor={key}>{label}</label>
                    <InfoTip label={`About ${label}`}>
                      <p>{help.text}</p>
                      <dl>
                        <dt>recommended</dt>
                        <dd>{help.recommended}</dd>
                        {help.allowed && (
                          <>
                            <dt>allowed</dt>
                            <dd>{help.allowed}</dd>
                          </>
                        )}
                        <dt>api field</dt>
                        <dd><code>{key}</code></dd>
                      </dl>
                    </InfoTip>
                  </div>
                  <input
                    id={key}
                    type={type}
                    inputMode={type === 'text' && key !== 'layer' ? 'decimal' : undefined}
                    value={customParams[key]}
                    placeholder={fallback === undefined ? 'auto' : String(fallback)}
                    onChange={e => onCustomChange(key, e.target.value)}
                  />
                </div>
              )
            })}
          </div>
          <p className="hint">Empty fields use the {CUSTOM_BASE_PRESET} preset's values.</p>
        </div>
      )}

      <div className="pipeline">
        <div className="choices" role="radiogroup" aria-labelledby="pipeline-label">
          <span id="pipeline-label" className="choices-label">pipeline</span>
          {(['fixed', 'adaptive'] as const).map(m => (
            <label className="choice" key={m}>
              <input
                type="radio"
                name="pipeline"
                value={m}
                checked={pipelineMode === m}
                onChange={() => onPipelineModeChange(m)}
              />
              <span className="mark" aria-hidden="true">{pipelineMode === m ? '(*)' : '( )'}</span>
              {m}
            </label>
          ))}
        </div>
        <p className="hint">
          {pipelineMode === 'fixed'
            ? 'Every cycle runs with the same settings.'
            : 'Each cycle dreams a little less, and backs off further when the image gets noisy or too busy with edges.'}
        </p>
      </div>

      <button type="submit" className="btn-primary" disabled={!canGenerate} aria-keyshortcuts="g">
        {running ? 'Generating…' : 'Generate'}
      </button>
      {!hasContent && <p className="hint">Choose a content image first.</p>}
    </form>
  )
}
