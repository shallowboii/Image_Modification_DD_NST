export interface CustomParams {
  cycles: string
  lr: string
  pyramid_size: string
  pyramid_ratio: string
  num_gradient_ascent_iterations: string
  num_iterations_nst: string
  style_weight: string
  layer: string
}

/** One preset as served by GET /presets (the backend reads utils/data/presets/presets.json). */
export interface Preset {
  id: string
  description?: string
  dd: {
    cycles?: number
    layer?: string[]
    lr?: number
    pyramid_size?: number
    pyramid_ratio?: number
    num_gradient_ascent_iterations?: number
  }
  nst: { num_steps?: number; style_path?: string; style_weight?: number }
}

/** Custom mode starts from this preset; empty fields keep its values (see main.py). */
export const CUSTOM_BASE_PRESET = 'Default'

const FIELDS: { key: keyof CustomParams; label: string; type: 'number' | 'text'; from: (p: Preset) => unknown }[] = [
  { key: 'cycles',                         label: 'cycles',              type: 'number', from: p => p.dd.cycles },
  { key: 'num_gradient_ascent_iterations', label: 'dream iterations',    type: 'number', from: p => p.dd.num_gradient_ascent_iterations },
  { key: 'lr',                             label: 'dream learning rate', type: 'text',   from: p => p.dd.lr },
  { key: 'layer',                          label: 'dream layer',         type: 'text',   from: p => p.dd.layer?.[0] },
  { key: 'pyramid_size',                   label: 'pyramid levels',      type: 'number', from: p => p.dd.pyramid_size },
  { key: 'pyramid_ratio',                  label: 'pyramid ratio',       type: 'text',   from: p => p.dd.pyramid_ratio },
  { key: 'num_iterations_nst',             label: 'style steps',         type: 'number', from: p => p.nst.num_steps },
  { key: 'style_weight',                   label: 'style weight',        type: 'text',   from: p => p.nst.style_weight },
]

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
            {FIELDS.map(({ key, label, type, from }) => {
              const fallback = base ? from(base) : undefined
              return (
                <div className="param-row" key={key}>
                  <label htmlFor={key}>{label}</label>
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
