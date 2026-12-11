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

/** What the user typed in Custom mode. Strings, because inputs give strings; '' means "use the base preset". */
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
