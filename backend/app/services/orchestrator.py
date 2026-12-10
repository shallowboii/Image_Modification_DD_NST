# backend/app/services/orchestrator.py
import json
import os
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .deepdream_service import run_deepdream_once, run_detail_pass
from .nst_service import run_nst
from .image_analyzer import analyze_image
from .adaptive_controller import AdaptiveController, DEFAULT_ADAPTIVE_CONFIG
from utils.utilities import utilities
from utils.utilities.constants import PRESET_FILE


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_presets():
    print("Loading presets from:", PRESET_FILE)
    if os.path.exists(PRESET_FILE):
        with open(PRESET_FILE) as f:
            return json.load(f)
    return {}


def _merge(user_val, preset_val, default=None):
    """Return user_val if not None, else preset_val if not None, else default.

    Uses explicit None checks so that falsy-but-valid values (e.g. 0.0) are
    respected instead of being silently replaced by the preset fallback.
    """
    if user_val is not None:
        return user_val
    if preset_val is not None:
        return preset_val
    return default


def _upsample_to_original(current_np, orig_w, orig_h, process_w):
    """
    If the original image was larger than the processing width, upsample
    the pipeline result back to original dimensions using Lanczos resampling.
    This keeps processing fast (at ~1080px) while delivering a full-size output.
    """
    out_h, out_w = current_np.shape[:2]
    if orig_w <= process_w:
        return current_np
    pil_img = Image.fromarray((np.clip(current_np, 0, 1) * 255).astype(np.uint8))
    pil_img = pil_img.resize((orig_w, orig_h), Image.LANCZOS)
    print(f"[Resolution] Upsampled {out_w}x{out_h} → {orig_w}x{orig_h} (Lanczos)")
    return np.array(pil_img).astype(np.float32) / 255.0


def _maybe_add_detail(current_np, dd_conf, parameters, dd_preset, upsampled, timing_out=None):
    """
    Optional full-resolution detail pass after the Lanczos upsample.

    Off by default (keeps existing outputs reproducible). Enabled by the
    `detail_pass` request parameter or a preset's dd.detail_pass. Only runs if
    the image was actually upsampled — otherwise the pipeline already worked at
    native resolution and there is no missing detail to add.

    Tunables (user override → preset → default):
      detail_lr          step size; default = the DD stage's lr
      detail_iterations  gradient-ascent steps; default 5
    (Defaults picked from a strength sweep: half the lr x3 steps was barely
    visible; lr x5 adds clear fine detail without destroying structure.)
    Layers and dream_blend are the same as the main DeepDream stage, so the
    added detail matches the preset's character.
    """
    enabled = _merge(parameters.get("detail_pass"), dd_preset.get("detail_pass"), False)
    if not enabled or not upsampled:
        return current_np

    conf = {
        **dd_conf,
        "lr": _merge(parameters.get("detail_lr"), dd_preset.get("detail_lr"), dd_conf["lr"]),
        "num_gradient_ascent_iterations": _merge(
            parameters.get("detail_iterations"), dd_preset.get("detail_iterations"), 5),
    }
    h, w = current_np.shape[:2]
    print(f"[Detail] Full-res DeepDream pass at {w}x{h}  "
          f"lr={conf['lr']:.4f}  iters={conf['num_gradient_ascent_iterations']}  layers={conf['layers_to_use']}")
    return _timed(timing_out, "detail_s", run_detail_pass, current_np, conf)


def _save_intermediate(img_np, path):
    """Save a HxWx3 float32 [0,1] numpy array as a JPEG."""
    arr = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=92)


def _plot_metrics(experiment_log, save_path, thresholds: dict | None = None):
    """Save a multi-panel plot of key metrics and parameters over cycles.

    `thresholds` is the controller config actually used (defaults to
    DEFAULT_ADAPTIVE_CONFIG) so the dashed lines match the real thresholds.
    """
    cfg = {**DEFAULT_ADAPTIVE_CONFIG, **(thresholds or {})}
    dd_entries  = [e for e in experiment_log if e["stage"] == "deepdream"]
    nst_entries = [e for e in experiment_log if e["stage"] == "nst"]

    cycles         = [e["cycle"] for e in dd_entries]
    hf_ratios_dd   = [e["metrics_before"].get("high_freq_ratio", 0) for e in dd_entries]
    edge_density_dd = [e["metrics_before"].get("edge_density", 0) for e in dd_entries]
    dream_weights  = [e["adjustments"].get("dream_weight", 1.0) for e in dd_entries]
    tv_weights     = [e["params_used"].get("tv_weight", 5e-4) for e in nst_entries]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Adaptív pipeline — metrikák és paraméterek alakulása", fontsize=13)

    axes[0, 0].plot(cycles, hf_ratios_dd, marker="o", color="coral")
    axes[0, 0].axhline(cfg["hf_noise_threshold"], linestyle="--", color="gray", linewidth=0.8, label="küszöb")
    axes[0, 0].set_title("Magas frekvenciás arány (DD előtt)")
    axes[0, 0].set_xlabel("Ciklus")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(cycles, edge_density_dd, marker="o", color="steelblue")
    axes[0, 1].axhline(cfg["edge_density_threshold"], linestyle="--", color="gray", linewidth=0.8, label="küszöb")
    axes[0, 1].set_title("Élsűrűség (DD előtt)")
    axes[0, 1].set_xlabel("Ciklus")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(cycles, dream_weights, marker="s", color="seagreen")
    axes[1, 0].set_title("Dream Weight (DD intenzitás)")
    axes[1, 0].set_xlabel("Ciklus")
    axes[1, 0].grid(alpha=0.3)

    nst_cycles = [e["cycle"] for e in nst_entries]
    axes[1, 1].plot(nst_cycles, tv_weights, marker="s", color="mediumpurple")
    axes[1, 1].set_title("NST TV súly (simaság)")
    axes[1, 1].set_xlabel("Ciklus")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


def _build_base_configs(input_path, parameters, dump_dir, presets=None):
    """Extract base DD/NST configs from parameters + preset.

    Accepts an optional pre-loaded presets dict to avoid a redundant file read
    when the caller already has it.
    """
    if presets is None:
        presets = load_presets()
    preset     = presets.get(parameters.get("preset", ""), {})
    dd_preset  = preset.get("dd", {})
    nst_preset = preset.get("nst", {})

    dd_conf = {
        "model_name":                      _merge(parameters.get("model_name"),      None,                              "RESNET50"),
        "pretrained_weights":              _merge(parameters.get("pretrained_weights"), None,                            "MYIMAGENET"),
        "img_width":                       _merge(parameters.get("img_width"),        None,                              1080),
        "pyramid_size":                    _merge(parameters.get("pyramid_size"),     dd_preset.get("pyramid_size"),     4),
        "pyramid_ratio":                   _merge(parameters.get("pyramid_ratio"),    dd_preset.get("pyramid_ratio"),    1.8),
        "num_gradient_ascent_iterations":  _merge(parameters.get("num_gradient_ascent_iterations"), dd_preset.get("num_gradient_ascent_iterations"), 10),
        "lr":                              _merge(parameters.get("lr"),               dd_preset.get("lr"),               0.09),
        "dream_blend":                     _merge(parameters.get("dream_blend"),      dd_preset.get("dream_blend"),      1.0),
        "layers_to_use":                   [parameters.get("layer")] if parameters.get("layer") else dd_preset.get("layer"),
        "use_noise":                       parameters.get("use_noise") or False,
        "dump_dir":                        dump_dir,
        "input_name":                      os.path.basename(input_path),
    }

    nst_conf = {
        "style_path":   _merge(parameters.get("style"),              nst_preset.get("style_path")),
        "num_steps":    _merge(parameters.get("num_iterations_nst"), nst_preset.get("num_steps"),    200),
        "style_weight": _merge(parameters.get("style_weight"),       nst_preset.get("style_weight"), 1e6),
        "tv_weight":    _merge(parameters.get("tv_weight"),          nst_preset.get("tv_weight"),    5e-4),
    }

    return dd_conf, nst_conf


# ─────────────────────────────────────────────────────────────────────────────
# Shared pipeline steps (used by both the fixed and the adaptive pipeline)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _PipelineRun:
    """Everything resolved once, before the first cycle."""
    dd_preset:  dict
    dd_conf:    dict
    nst_conf:   dict
    num_cycles: int
    process_w:  int
    orig_w:     int
    orig_h:     int
    image:      np.ndarray


def _prepare(input_path, parameters, dump_dir) -> _PipelineRun:
    """Resolve preset + overrides, validate them, and load the image at processing width."""
    os.makedirs(dump_dir, exist_ok=True)
    presets   = load_presets()
    dd_preset = presets.get(parameters.get("preset", ""), {}).get("dd", {})
    dd_conf, nst_conf = _build_base_configs(input_path, parameters, dump_dir, presets=presets)

    # Fail before doing any work (the fixed pipeline used to notice a missing
    # style only after its first DeepDream stage had already run).
    if not nst_conf["style_path"]:
        raise ValueError(
            "No style image provided and no preset style configured. "
            "Upload a style image or choose a preset that includes one."
        )

    process_w = dd_conf["img_width"]
    with Image.open(input_path) as _im:
        orig_w, orig_h = _im.size
    print(f"[Resolution] Original: {orig_w}x{orig_h}  Processing at width: {process_w}")

    return _PipelineRun(
        dd_preset=dd_preset,
        dd_conf=dd_conf,
        nst_conf=nst_conf,
        num_cycles=_merge(parameters.get("cycles"), dd_preset.get("cycles"), 3),
        process_w=process_w,
        orig_w=orig_w,
        orig_h=orig_h,
        image=utilities.load_image(input_path, target_shape=process_w),
    )


def _timed(timing_out, key, fn, *args, **kwargs):
    """Call fn and add its wall-clock seconds to timing_out[key] (if timing was requested)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    if timing_out is not None:
        timing_out[key] = timing_out.get(key, 0.0) + (time.perf_counter() - t0)
    return result


def _dream(current, dd_conf, timing_out):
    """One DeepDream stage, timed as dd_s."""
    return _timed(timing_out, "dd_s", run_deepdream_once, current, dd_conf)


def _style(current, nst_conf, timing_out):
    """One style-transfer stage, timed as nst_s."""
    return _timed(timing_out, "nst_s", run_nst, current, nst_conf["style_path"],
                  num_steps=nst_conf["num_steps"],
                  style_weight=nst_conf["style_weight"],
                  tv_weight=nst_conf["tv_weight"])


def _finish(current, run: _PipelineRun, parameters, input_path, dump_dir, timing_out):
    """Upsample to the original size, run the optional detail pass, save. Returns the path."""
    current = _upsample_to_original(current, run.orig_w, run.orig_h, run.process_w)
    current = _maybe_add_detail(current, run.dd_conf, parameters, run.dd_preset,
                                upsampled=run.orig_w > run.process_w, timing_out=timing_out)
    return utilities.save_and_maybe_display_image(
        {"dump_dir": dump_dir, "should_display": False, "input_name": os.path.basename(input_path)},
        current,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fixed cyclic pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_cyclic_pipeline(input_path, parameters, dump_dir, timing_out: dict | None = None):
    """
    Fixed DD → NST cyclic pipeline: every cycle uses the same parameters.

    input_path: path to input image
    parameters: dict of params (preset name and/or individual overrides)
    dump_dir:   where to save the final result
    timing_out: optional dict that receives accumulated dd_s / nst_s / detail_s seconds
    returns:    final output path
    """
    print("Starting cyclic pipeline  input:", input_path,
          " preset:", parameters.get("preset", ""),
          " dump_dir:", dump_dir)

    run = _prepare(input_path, parameters, dump_dir)
    dd, nst = run.dd_conf, run.nst_conf
    current = run.image

    for c in range(1, run.num_cycles + 1):
        print(f"Cycle {c}/{run.num_cycles} [DeepDream] "
              f"lr={dd['lr']}  iters={dd['num_gradient_ascent_iterations']}"
              f"  pyramid={dd['pyramid_size']}  blend={dd['dream_blend']}")
        current = _dream(current, dd, timing_out)

        print(f"Cycle {c}/{run.num_cycles} [NST] "
              f"steps={nst['num_steps']}  style_w={nst['style_weight']:.0e}  tv_w={nst['tv_weight']:.2e}")
        current = _style(current, nst, timing_out)

    out_path = _finish(current, run, parameters, input_path, dump_dir, timing_out)
    print("Final output saved to:", out_path)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_adaptive_cyclic_pipeline(
    input_path: str,
    parameters: dict,
    dump_dir: str,
    adaptive_config: dict | None = None,
    save_intermediates: bool = True,
    plot_metrics: bool = False,
    timing_out: dict | None = None,
) -> str:
    """
    Adaptive DD → NST cyclic pipeline.

    Same setup and ending as the fixed pipeline (_prepare / _finish), but before
    every stage the current image is analysed and AdaptiveController adjusts that
    stage's parameters.

    Parameters
    ----------
    input_path        : absolute path to the input content image
    parameters        : same parameter dict used by the fixed pipeline
    dump_dir          : directory for the final result and experiment artifacts
    adaptive_config   : optional dict to override AdaptiveController defaults
    save_intermediates: if True, save one JPEG per (cycle, stage) pair
    plot_metrics      : if True, save a metrics/parameter evolution plot
    timing_out        : optional dict that receives accumulated dd_s / nst_s / detail_s seconds

    Returns
    -------
    Absolute path to the final output image.
    """
    run = _prepare(input_path, parameters, dump_dir)
    print(f"\n[Adaptive] Starting adaptive pipeline  cycles={run.num_cycles}  input={input_path}")

    controller = AdaptiveController(run.dd_conf, run.nst_conf, config=adaptive_config)
    current = run.image

    for c in range(1, run.num_cycles + 1):
        print(f"\n[Adaptive] ── Cycle {c}/{run.num_cycles} ──────────────────────────────")

        # ── DeepDream stage ───────────────────────────────────────────────
        metrics_pre_dd = analyze_image(current)
        print(f"  [DD pre-metrics]  hf={metrics_pre_dd['high_freq_ratio']:.3f}"
              f"  edge={metrics_pre_dd['edge_density']:.3f}"
              f"  sat={metrics_pre_dd['mean_saturation']:.3f}"
              f"  contrast={metrics_pre_dd['contrast']:.3f}")

        dd_conf = controller.adjust_dd(metrics_pre_dd, cycle=c)
        print(f"  [DD params]  lr={dd_conf['lr']}  iters={dd_conf['num_gradient_ascent_iterations']}"
              f"  pyramid={dd_conf['pyramid_size']}  dream_weight={controller.dream_weight:.3f}")

        current = _dream(current, dd_conf, timing_out)
        if save_intermediates:
            path = os.path.join(dump_dir, f"cycle_{c:02d}_deepdream.jpg")
            _save_intermediate(current, path)
            print(f"  ↳ Intermediate saved: {path}")

        # ── NST stage ─────────────────────────────────────────────────────
        metrics_pre_nst = analyze_image(current)
        print(f"  [NST pre-metrics] hf={metrics_pre_nst['high_freq_ratio']:.3f}"
              f"  edge={metrics_pre_nst['edge_density']:.3f}")

        nst_conf = controller.adjust_nst(metrics_pre_nst, cycle=c)
        print(f"  [NST params]  steps={nst_conf['num_steps']}"
              f"  style_w={nst_conf['style_weight']:.0e}"
              f"  tv_w={nst_conf['tv_weight']:.2e}")

        current = _style(current, nst_conf, timing_out)
        if save_intermediates:
            path = os.path.join(dump_dir, f"cycle_{c:02d}_nst.jpg")
            _save_intermediate(current, path)
            print(f"  ↳ Intermediate saved: {path}")

    out_path = _finish(current, run, parameters, input_path, dump_dir, timing_out)
    print(f"\n[Adaptive] Final output saved: {out_path}")

    # ── Save experiment log ───────────────────────────────────────────────
    log_path = os.path.join(dump_dir, "experiment_log.json")
    with open(log_path, "w") as f:
        json.dump(controller.log, f, indent=2, default=str)
    print(f"[Adaptive] Experiment log saved: {log_path}")

    # ── Optional metrics plot ─────────────────────────────────────────────
    if plot_metrics and controller.log:
        plot_path = os.path.join(dump_dir, "metrics_plot.png")
        _plot_metrics(controller.log, plot_path, thresholds=controller.cfg)
        print(f"[Adaptive] Metrics plot saved: {plot_path}")

    return out_path
