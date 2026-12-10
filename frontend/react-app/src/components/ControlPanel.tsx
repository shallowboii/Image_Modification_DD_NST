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
  dd: { cycles?: number; layer?: string[] }
  nst: { num_steps?: number; style_path?: string }
}

/** "2 cycles · quick preview" — built from the preset's own data so it can't go stale. */
function presetSummary(p: Preset): string {
  const cycles = p.dd.cycles ?? 3
  const parts = [`${cycles} cycle${cycles === 1 ? '' : 's'}`]
  if (p.description) parts.push(p.description)
  return parts.join(' · ')
}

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
  disabled: boolean
}

export default function ControlPanel({
  presets, presetsError,
  modeTab, onModeTabChange,
  preset, onPresetChange,
  pipelineMode, onPipelineModeChange,
  customParams, onCustomChange,
  onGenerate, disabled,
}: Props) {
  return (
    <div className="card">
      <div className="card-title">Settings</div>

      <div className="tabs">
        <button className={`tab-btn ${modeTab === 'preset' ? 'active' : ''}`} onClick={() => onModeTabChange('preset')}>
          Preset
        </button>
        <button className={`tab-btn ${modeTab === 'custom' ? 'active' : ''}`} onClick={() => onModeTabChange('custom')}>
          Custom
        </button>
      </div>

      {modeTab === 'preset' ? (
        <div className="preset-list">
          {presetsError && <div className="preset-desc">{presetsError}</div>}
          {!presetsError && presets.length === 0 && <div className="preset-desc">Loading presets…</div>}
          {presets.map(p => (
            <button
              key={p.id}
              className={`preset-btn ${preset === p.id ? 'selected' : ''}`}
              onClick={() => onPresetChange(p.id)}
            >
              <div>
                <div className="preset-name">{p.id}</div>
                <div className="preset-desc">{presetSummary(p)}</div>
              </div>
            </button>
          ))}
        </div>
      ) : (
        <div className="params-grid">
          {([
            ['cycles',                          'Cycles',      'number'],
            ['lr',                              'Dream LR',    'text'],
            ['pyramid_size',                    'Pyramid',     'number'],
            ['pyramid_ratio',                   'Pyr. ratio',  'text'],
            ['num_gradient_ascent_iterations',  'DD iters',    'number'],
            ['num_iterations_nst',              'NST steps',   'number'],
            ['style_weight',                    'Style w.',    'text'],
            ['layer',                           'DD layer',    'text'],
          ] as [keyof CustomParams, string, string][]).map(([key, label, type]) => (
            <div className="param-field" key={key}>
              <label htmlFor={key}>{label}</label>
              <input
                id={key}
                type={type}
                value={customParams[key]}
                placeholder="auto"
                onChange={e => onCustomChange(key, e.target.value)}
              />
            </div>
          ))}
        </div>
      )}

      {/* Pipeline mode toggle — shown in both tabs */}
      <div className="mode-toggle">
        {(['fixed', 'adaptive'] as const).map(m => (
          <button
            key={m}
            className={`mode-toggle-btn ${pipelineMode === m ? 'active' : ''}`}
            onClick={() => onPipelineModeChange(m)}
          >
            {m.charAt(0).toUpperCase() + m.slice(1)}
          </button>
        ))}
      </div>

      <button className="generate-btn" onClick={onGenerate} disabled={disabled}>
        {disabled ? 'Generating…' : 'Generate'}
      </button>
    </div>
  )
}
