import type { CustomParams, Preset } from './types'

/** Custom mode starts from this preset; empty fields keep its values (see main.py). */
export const CUSTOM_BASE_PRESET = 'Default'

export interface CustomField {
  /** Form field name sent to POST /generate. */
  key: keyof CustomParams
  label: string
  type: 'number' | 'text'
  /** Reads this setting from a preset, to show as the placeholder. */
  from: (p: Preset) => unknown
  /** Shown by the (i) button next to the field. */
  help: {
    text: string
    /** Range the built-in presets stay within. */
    recommended: string
    /** Hard limit the server enforces, if it has one. */
    allowed?: string
  }
}

/*
 * The rows of the Custom form, top to bottom. Edit the help texts here.
 * Recommended ranges come from utils/data/presets/presets.json.
 */
export const CUSTOM_FIELDS: CustomField[] = [
  {
    key: 'cycles',
    label: 'cycles',
    type: 'number',
    from: p => p.dd.cycles,
    help: {
      text: 'How many times the image goes through dream, then style. Each cycle builds on the one before, so the effect gets stronger and the run gets longer.',
      recommended: '1 to 4',
      allowed: '1 to 10, whole numbers',
    },
  },
  {
    key: 'num_gradient_ascent_iterations',
    label: 'dream iterations',
    type: 'number',
    from: p => p.dd.num_gradient_ascent_iterations,
    help: {
      text: 'Dream steps at each pyramid level. More steps grow stronger patterns and take longer.',
      recommended: '3 to 20',
    },
  },
  {
    key: 'lr',
    label: 'dream learning rate',
    type: 'text',
    from: p => p.dd.lr,
    help: {
      text: 'How big each dream step is. Higher values give bolder patterns, but also more noise.',
      recommended: '0.015 to 0.07',
    },
  },
  {
    key: 'layer',
    label: 'dream layer',
    type: 'text',
    from: p => p.dd.layer?.[0],
    help: {
      text: 'Which part of the network the dream amplifies. layer1 brings out fine texture, layer2 small patterns, layer3 object parts, layer4 whole shapes. Replaces the preset\'s layer list.',
      recommended: 'layer1 (subtle) to layer3 (strong)',
      allowed: 'layer1, layer2, layer3, layer4',
    },
  },
  {
    key: 'pyramid_size',
    label: 'pyramid levels',
    type: 'number',
    from: p => p.dd.pyramid_size,
    help: {
      text: 'How many sizes the image is dreamt at, from small up to full size. More levels let patterns grow larger and spread across the image.',
      recommended: '3 to 7',
      allowed: '1 to 10, whole numbers',
    },
  },
  {
    key: 'pyramid_ratio',
    label: 'pyramid ratio',
    type: 'text',
    from: p => p.dd.pyramid_ratio,
    help: {
      text: 'Size step between two pyramid levels. A bigger ratio makes the smallest level tinier, which gives larger, rougher patterns.',
      recommended: '1.4 to 1.8',
    },
  },
  {
    key: 'num_iterations_nst',
    label: 'style steps',
    type: 'number',
    from: p => p.nst.num_steps,
    help: {
      text: 'Optimizer steps for the style transfer. More steps paint the style in more fully; the time grows with the count.',
      recommended: '80 to 400',
    },
  },
  {
    key: 'style_weight',
    label: 'style weight',
    type: 'text',
    from: p => p.nst.style_weight,
    help: {
      text: 'How much the style image counts against the content. Higher looks more painted, lower keeps the photo recognizable. 1e6 means 1000000.',
      recommended: '5e5 to 2e6',
    },
  },
]
