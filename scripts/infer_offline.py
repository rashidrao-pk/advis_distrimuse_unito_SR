#!/usr/bin/env python3
"""Run trained safety-area models on folders, video files, or ROS bags."""

import argparse
import csv
import json
import re
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from matplotlib import colormaps
from scipy.ndimage import gaussian_filter, minimum_filter
from tqdm import tqdm

import utils_model as utmc
from utils_model import Decoder, Discriminator, Encoder

try:
    from tass_cython_distance import (
        compute_distance_offset as distance_offset_cython,
        compute_minimization_offset as minimization_offset_cython,
    )
    CYTHON_TAAS_MODULE = "tass_cython_distance"
except ImportError:
    # Backward compatibility for environments that built the first extension.
    try:
        from taas_cython import distance_offset as distance_offset_cython
        CYTHON_TAAS_MODULE = "taas_cython (legacy)"
    except ImportError:
        distance_offset_cython = None
        CYTHON_TAAS_MODULE = None
    minimization_offset_cython = None


ALL_AREAS = ("PLeft", "PRight", "RoboArm", "ConvBelt")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "cf_dataset_epito.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Offline anomaly inference for cropped data, frames, MP4, or rosbag."
    )
    parser.add_argument(
        "--input_type", required=True,
        choices=("cropped", "frames", "video", "rosbag"),
    )
    parser.add_argument(
        "--input", type=Path,
        help="Input path. Cropped mode defaults to data.training from --config.",
    )
    parser.add_argument(
        "--scenario",
        help=(
            "Scenario ID such as 13_1. Rosbags are resolved under "
            "data.dataset_base/rosbags; videos under "
            "data.dataset_base/extracted_frames/<scenario>/<camera>/video."
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset_version", default="V6")
    parser.add_argument("--safety_areas", nargs="+", default=list(ALL_AREAS))
    parser.add_argument(
        "--mask", action="append", default=[], metavar="AREA=PATH",
        help="Full-frame mask. Repeat once per selected area.",
    )
    parser.add_argument(
        "--topic", default="/camera/back_view/image_raw",
        help=(
            "Image topic used in rosbag mode. In video scenario mode, its camera "
            "component selects the video directory (for example, back_view)."
        ),
    )
    parser.add_argument("--checkpoints", type=Path)
    #------------------------------------------------------------------------------------------
    # Threshold calibration options. These must match the values used during training.
    parser.add_argument("--threshold_dir", type=Path)
    parser.add_argument(
        "--threshold_calibration_mode", "--threshold-calibration-mode",
        choices=("auto", "test", "val"), default="auto",
        help=(
            "Threshold source to load: test, val, or auto. Auto prefers test, "
            "then val, then a legacy unprefixed file (default: auto)."
        ),
    )
    parser.add_argument("--threshold_strategy", choices=("max", "percentile", "mean_std", "f1c"),
                        default="percentile",
                        help="Calibration strategy to load (default: max).")
    parser.add_argument("--threshold_percentile", default=99.0, type=float)
    parser.add_argument(
        "--threshold_amplification", "--threshold-amplification",
        "--threshold_amplification_factor", "--threshold-amplification-factor",
        nargs="+", type=float, default=[1.0],
        help=(
            "Multiply calibrated thresholds before detection. Provide one "
            "positive factor for all selected areas, or one factor per area "
            "in --safety_areas order (ALL order: PLeft PRight RoboArm ConvBelt)."
        ),
    )
    parser.add_argument("--offset", type=int, default=3,
                        help="TAAS neighborhood offset used during threshold calibration (default: 3).")
    parser.add_argument("--sigma", type=float, default=1.5,
                        help="TAAS Gaussian smoothing sigma used during calibration (default: 1.5).")
    parser.add_argument("--quantile", type=float, default=0.99,
                        help="TAAS spatial score quantile used during calibration (default: 0.99).")
    #------------------------------------------------------------------------------------------
    parser.add_argument("--latent_dims", type=int)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--skip-first", "--skip_first", dest="skip_first", type=int, default=0)
    parser.add_argument("--max_frames", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--model_variant", choices=("old", "new"), default="old")
    parser.add_argument("--output_csv", type=Path)
    parser.add_argument("--output_video", type=Path)
    parser.add_argument("--timeline_video", type=Path)
    parser.add_argument("--timeline_png", type=Path)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--save-video", dest="save_video", action="store_true",
        help="Save detection MP4, timeline MP4, and final timeline PNG in addition to CSV.",
    )
    output_mode.add_argument(
        "--scores-only", dest="save_video", action="store_false",
        help="Save only the scores CSV and skip all video/timeline rendering.",
    )
    parser.set_defaults(save_video=None)
    parser.add_argument("--output_fps", type=float, default=25.0)
    parser.add_argument(
        "--add_score_name", "--add-score-name", action="store_true",
        help=(
            "Add the anomaly-score function used for threshold calibration and "
            "the function used during inference to the dashboard details panel."
        ),
    )
    parser.add_argument(
        "--add_fps_details", "--add-fps-details", action="store_true",
        help="Add current processing FPS and configured output FPS to the dashboard.",
    )
    parser.add_argument(
        "--profile_timing", "--profile-timing", action="store_true",
        help=(
            "Measure and print time spent in input decoding, preprocessing, model "
            "inference, TAAS phases, dashboard rendering, and video writing."
        ),
    )
    parser.add_argument(
        "--taas_backend", "--taas-backend",
        choices=("auto", "cython", "numpy"), default="auto",
        help=(
            "TAAS offset backend. 'auto' uses the compiled Cython extension when "
            "available and otherwise falls back to NumPy (default: auto)."
        ),
    )
    parser.add_argument(
        "--taas_variant", "--taas-variant",
        choices=("canonical", "minimization"), default="canonical",
        help=(
            "TAAS definition: canonical compares each input pixel with nearby "
            "reconstruction pixels; minimization applies a local minimum filter "
            "to the aligned residual map (default: canonical)."
        ),
    )
    parser.add_argument(
        "--rolling", type=str.lower, choices=("none", "mean", "min", "max"),
        default="none",
        help=(
            "Temporal score policy per safety area: none, mean, min, or max "
            "(default: none). The rolling score is used for threshold decisions."
        ),
    )
    parser.add_argument(
        "--rolling_window", "--rolling-window", type=int, default=5,
        help="Number of recent frames in the rolling score window (default: 5).",
    )
    parser.add_argument("--timeline_history", type=int, default=500)
    parser.add_argument("--timeline_seconds", type=float, default=4.0)
    args = parser.parse_args()

    if args.frame_stride < 1:
        parser.error("--frame_stride must be at least 1")
    if args.skip_first < 0:
        parser.error("--skip-first must be zero or greater")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max_frames must be at least 1")
    if args.rolling_window < 1:
        parser.error("--rolling_window must be at least 1")
    if args.offset < 0 or args.sigma < 0 or not 0.0 <= args.quantile <= 1.0:
        parser.error(
            "--offset and --sigma must be non-negative; --quantile must be in [0, 1]"
        )
    if args.output_fps <= 0 or args.timeline_history < 2 or args.timeline_seconds < 0:
        parser.error(
            "--output_fps must be positive, --timeline_history at least 2, "
            "and --timeline_seconds non-negative"
        )
    if len(args.safety_areas) == 1 and args.safety_areas[0].upper() == "ALL":
        args.safety_areas = list(ALL_AREAS)
    unknown = sorted(set(args.safety_areas).difference(ALL_AREAS))
    if unknown:
        parser.error(f"Unknown safety area(s): {', '.join(unknown)}")
    try:
        args.threshold_amplification_by_area = resolve_threshold_amplifications(
            args.threshold_amplification, args.safety_areas
        )
    except ValueError as exc:
        parser.error(str(exc))
    explicit_video_path = any((args.output_video, args.timeline_video, args.timeline_png))
    if args.save_video is False and explicit_video_path:
        parser.error(
            "--scores-only cannot be combined with --output_video, "
            "--timeline_video, or --timeline_png"
        )
    if args.save_video is None:
        args.save_video = True
    return args


def resolve_threshold_amplifications(values, safety_areas):
    """Map one shared or one-per-area threshold factor to selected areas."""
    factors = [float(value) for value in values]
    areas = list(safety_areas)
    if len(factors) == 1:
        factors *= len(areas)
    elif len(factors) != len(areas):
        raise ValueError(
            "--threshold_amplification requires either one value or exactly "
            f"{len(areas)} values for: {', '.join(areas)}"
        )
    if any(not np.isfinite(value) or value <= 0 for value in factors):
        raise ValueError("--threshold_amplification values must be finite and positive")
    return OrderedDict(zip(areas, factors))


class TimingProfiler:
    """Accumulate wall-clock timings and report cost per processed source frame."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.totals = defaultdict(float)
        self.calls = defaultdict(int)
        self.source_frames = 0
        self.wall_started = time.perf_counter()

    @contextmanager
    def measure(self, phase):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(phase, time.perf_counter() - started)

    def record(self, phase, elapsed):
        if self.enabled:
            self.totals[phase] += elapsed
            self.calls[phase] += 1

    def report(self):
        if not self.enabled:
            return
        measured = sum(self.totals.values())
        frames = max(self.source_frames, 1)
        print("\n[timing] Phase breakdown (GPU/MPS calls synchronized):")
        print(
            f"{'Phase':<28} {'Total s':>10} {'Calls':>9} "
            f"{'ms/call':>11} {'ms/frame':>11} {'Share':>8}"
        )
        print("-" * 83)
        for phase, total in sorted(
            self.totals.items(), key=lambda item: item[1], reverse=True
        ):
            calls = self.calls[phase]
            share = 100.0 * total / measured if measured else 0.0
            print(
                f"{phase:<28} {total:>10.3f} {calls:>9,d} "
                f"{1000.0 * total / calls:>11.3f} "
                f"{1000.0 * total / frames:>11.3f} {share:>7.1f}%"
            )
        accounted_fps = frames / measured if measured else 0.0
        wall_elapsed = time.perf_counter() - self.wall_started
        wall_fps = self.source_frames / wall_elapsed if wall_elapsed else 0.0
        print("-" * 83)
        print(
            f"[timing] {self.source_frames:,} source frames; summed-phase rate "
            f"{accounted_fps:.2f} fps; end-to-end rate {wall_fps:.2f} fps. "
            "Phase shares overlap only where explicitly nested."
        )


def synchronize_device(device):
    """Make accelerator timing accurate; no-op for CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def resolve_taas_backend(requested):
    if requested == "auto":
        return "cython" if distance_offset_cython is not None else "numpy"
    if requested == "cython" and distance_offset_cython is None:
        raise RuntimeError(
            "--taas_backend cython requested, but the extension is not built. Run: "
            "python scripts/setup_taas_cython.py build_ext --inplace"
        )
    return requested


def scenario_id_from_rosbag(path):
    """Return IDs such as 13_1 from Jul27_Scenario_13_1_... names."""
    match = re.search(r"(?:^|_)Scenario_(\d+_\d+)(?:_|$)", path.name, re.IGNORECASE)
    return match.group(1) if match else None


def resolve_rosbag_scenario(scenario_id, data_config):
    scenario_id = re.sub(r"^Scenario_", "", str(scenario_id), flags=re.IGNORECASE)
    if not re.fullmatch(r"\d+_\d+", scenario_id):
        raise ValueError(f"Invalid scenario ID {scenario_id!r}; expected a value like 13_1")
    dataset_base = data_config.get("dataset_base")
    if not dataset_base:
        raise ValueError("Scenario lookup requires data.dataset_base in --config")
    rosbag_root = Path(dataset_base).expanduser() / "rosbags"
    matches = sorted(rosbag_root.glob(f"*_Scenario_{scenario_id}_*"))
    if len(matches) != 1:
        names = ", ".join(path.name for path in matches) or "none"
        raise ValueError(
            f"Expected one rosbag for scenario {scenario_id} under {rosbag_root}; "
            f"found {len(matches)}: {names}"
        )
    return matches[0].resolve(), scenario_id


def normalized_scenario_id(scenario_id):
    scenario_id = re.sub(r"^Scenario_", "", str(scenario_id), flags=re.IGNORECASE)
    if not re.fullmatch(r"\d+_\d+", scenario_id):
        raise ValueError(f"Invalid scenario ID {scenario_id!r}; expected a value like 13_1")
    return scenario_id


def camera_name_from_topic(topic):
    parts = [part for part in str(topic).split("/") if part]
    if len(parts) >= 2 and parts[0] == "camera":
        return parts[1]
    raise ValueError(
        f"Cannot determine camera from topic {topic!r}; expected "
        "a topic such as /camera/back_view/image_raw"
    )


def resolve_video_scenario(scenario_id, data_config, topic):
    """Resolve a generated scenario MP4 using the dataset directory convention."""
    scenario_id = normalized_scenario_id(scenario_id)
    dataset_base = data_config.get("dataset_base")
    if not dataset_base:
        raise ValueError("Scenario lookup requires data.dataset_base in --config")
    camera = camera_name_from_topic(topic)
    dataset_root = Path(dataset_base).expanduser()
    filename = f"s-{scenario_id}_c-{camera}.mp4"
    candidates = (
        dataset_root / "extracted_frames" / scenario_id / camera / "video" / filename,
        dataset_root / "videos" / filename,
    )
    video_path = next((path for path in candidates if path.is_file()), None)
    if video_path is None:
        expected = "\n  ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"Scenario video not found. Checked:\n  {expected}\n"
            "Generate it with process_rosbags_to_dataset.py --process-to video, "
            "or provide the video directly with --input."
        )
    return video_path.resolve(), scenario_id


def resolve_path(value, repository_root):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repository_root / path).resolve()


def threshold_variant_tag(strategy, offset, sigma, quantile):
    """Return the filename tag shared by calibration and inference outputs."""
    return f"{strategy}_off{offset}_sig{sigma}_q{quantile}"


def taas_variant_tag(variant):
    return "" if variant == "canonical" else f"_taas-{variant}"


def rolling_variant_tag(policy, window):
    """Return a filename suffix only when temporal stabilization is active."""
    return "" if policy == "none" else f"_roll{policy}_w{window}"


def threshold_amplification_variant_tag(mapping):
    """Return a filename suffix when any effective threshold is amplified."""
    factors = list(mapping.values())
    if not factors or all(np.isclose(value, 1.0) for value in factors):
        return ""
    return "_amp-" + "-".join(f"{value:g}" for value in factors)


def calibration_mode_variant_tag(calibration_modes):
    """Return the filename tag for the threshold calibration source(s)."""
    values = (
        calibration_modes.values()
        if hasattr(calibration_modes, "values") else calibration_modes
    )
    modes = []
    for value in values:
        mode = str(value or "legacy-unspecified").strip().lower()
        mode = {
            "validation": "val",
            "legacy-unspecified": "legacy",
        }.get(mode, mode)
        mode = re.sub(r"[^a-z0-9-]+", "-", mode).strip("-") or "unknown"
        if mode not in modes:
            modes.append(mode)
    return "_cal-" + "-".join(modes or ["unknown"])


def load_settings(args):
    repository_root = Path(__file__).resolve().parent.parent
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}

    data_config = config.get("data") or {}
    model_config = config.get("models") or {}
    args.scenario_id = None
    if args.input_type in {"rosbag", "video"}:
        if args.scenario and args.input is not None:
            raise ValueError(
                f"Use either --scenario or --input for {args.input_type} mode, not both"
            )
        scenario = args.scenario
        if args.input_type == "rosbag" and scenario is None and args.input is not None:
            candidate = args.input.expanduser()
            if len(candidate.parts) == 1 and not candidate.exists():
                scenario = str(args.input)
        if scenario is not None:
            if args.input_type == "rosbag":
                args.input, args.scenario_id = resolve_rosbag_scenario(
                    scenario, data_config
                )
            else:
                args.input, args.scenario_id = resolve_video_scenario(
                    scenario, data_config, args.topic
                )
    if args.input is None:
        if args.input_type != "cropped" or not data_config.get("training"):
            raise ValueError(
                "Provide --input, or use --scenario ID for rosbag/video mode"
            )
        args.input = Path(data_config["training"])
    args.input = args.input.expanduser().resolve()
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")
    if args.input_type == "rosbag" and args.scenario_id is None:
        args.scenario_id = scenario_id_from_rosbag(args.input)

    checkpoint_value = args.checkpoints or model_config.get("checkpoints")
    if not checkpoint_value:
        checkpoint_value = f"results/{args.dataset_version}/train/models"
    args.checkpoints = resolve_path(checkpoint_value, repository_root)
    args.threshold_dir = (
        args.threshold_dir.expanduser().resolve()
        if args.threshold_dir
        else repository_root / "results" / args.dataset_version / "thresholds"
    )
    args.latent_dims = args.latent_dims or int(model_config.get("latent_dims", 64))
    args.config_masks_dir = None
    if data_config.get("masks"):
        args.config_masks_dir = Path(data_config["masks"]).expanduser().resolve()

    # Resolve thresholds before constructing default output names. Reuse these
    # exact configs in load_models so the calibration-mode filename tag always
    # describes the thresholds actually used for inference.
    args.resolved_threshold_configs = OrderedDict()
    args.threshold_calibration_by_area = OrderedDict()
    for area in args.safety_areas:
        threshold_config = load_threshold(
            args.threshold_dir,
            area,
            args.threshold_strategy,
            args.threshold_percentile,
            args.offset,
            args.sigma,
            args.quantile,
            args.taas_variant,
            args.threshold_calibration_mode,
        )
        args.resolved_threshold_configs[area] = threshold_config
        args.threshold_calibration_by_area[area] = threshold_config[
            "calibration_mode"
        ]

    variant_tag = threshold_variant_tag(
        args.threshold_strategy, args.offset, args.sigma, args.quantile
    )
    variant_tag += calibration_mode_variant_tag(
        args.threshold_calibration_by_area
    )
    variant_tag += taas_variant_tag(args.taas_variant)
    variant_tag += rolling_variant_tag(args.rolling, args.rolling_window)
    variant_tag += threshold_amplification_variant_tag(
        args.threshold_amplification_by_area
    )
    args.output_csv = (
        args.output_csv.expanduser().resolve()
        if args.output_csv
        else repository_root / "results" / args.dataset_version / "offline_inference" /
        f"{args.input_type}_{args.scenario}_{variant_tag}_scores.csv"
    )
    output_root = args.output_csv.parent
    scenario_id = args.scenario_id
    default_video_name = (
        f"{args.input_type}_{scenario_id}_{variant_tag}_detections.mp4"
        if scenario_id
        else f"{args.input_type}_{variant_tag}_detections.mp4"
    )
    args.output_video = (
        args.output_video.expanduser().resolve()
        if args.output_video else output_root / "videos" / default_video_name
    )
    args.timeline_video = (
        args.timeline_video.expanduser().resolve()
        if args.timeline_video else output_root / "videos" / f"{args.input_type}_{scenario_id}_{variant_tag}_timeline.mp4"
    )
    args.timeline_png = (
        args.timeline_png.expanduser().resolve()
        if args.timeline_png else output_root / f"{args.input_type}_{scenario_id}_{variant_tag}_timeline.png"
    )
    return args


def parse_masks(values, areas, masks_dir=None):
    masks = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --mask {value!r}; expected AREA=PATH")
        area, raw_path = value.split("=", 1)
        if area in masks:
            raise ValueError(f"Duplicate mask for {area}")
        path = Path(raw_path).expanduser().resolve()
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read mask for {area}: {path}")
        masks[area] = mask
    missing = [area for area in areas if area not in masks]
    if missing and masks_dir and masks_dir.is_dir():
        candidates = [
            path for path in masks_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        for area in missing:
            matches = [path for path in candidates if area.lower() in path.stem.lower()]
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple masks found for {area} in {masks_dir}; "
                    "use --mask AREA=PATH"
                )
            if matches:
                mask = cv2.imread(str(matches[0]), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise RuntimeError(f"Cannot read mask for {area}: {matches[0]}")
                masks[area] = mask
                print(f"[mask] {area}: {matches[0]}")
    missing = [area for area in areas if area not in masks]
    if missing:
        raise ValueError(
            "Full-frame input requires masks for: " + ", ".join(missing)
        )
    return masks


def load_threshold(
    threshold_dir, area, strategy="percentile", threshold_percentiles=99.0,
    offset=1, sigma=1.0, quantile=0.99, taas_variant="canonical",
    calibration_mode="auto",
):
    area_dir = threshold_dir / area
    variant_suffix = taas_variant_tag(taas_variant)
    strategy_tag = (
        strategy if strategy in {"f1c", "max"}
        else f"{strategy}{threshold_percentiles}"
    )
    variant_tail = (
        f"threshold_{area}_{strategy_tag}_off{offset}"
        f"_sig{sigma}_q{quantile}{variant_suffix}.json"
    )
    # Calibration filenames include their source mode. Prefer a supervised
    # test calibration when it exists, then a normal-validation calibration,
    # while retaining support for thresholds created before mode prefixes
    # were introduced.
    if calibration_mode == "auto":
        requested_modes = ("test", "val", "legacy")
    elif calibration_mode in {"test", "val"}:
        requested_modes = (calibration_mode,)
    else:
        raise ValueError(
            "calibration_mode must be one of: auto, test, val"
        )
    mode_variant_names = {
        "test": variant_tail.replace("threshold_", "threshold_test_", 1),
        "val": variant_tail.replace("threshold_", "threshold_val_", 1),
        "legacy": variant_tail,
    }
    candidates = [
        (area_dir / mode_variant_names[mode], mode)
        for mode in requested_modes
    ]
    if taas_variant == "canonical":
        aliases = {
            "test": area_dir / f"threshold_test_{area}_{strategy}.json",
            "val": area_dir / f"threshold_val_{area}_{strategy}.json",
            "legacy": area_dir / f"threshold_{area}_{strategy}.json",
        }
        candidates.extend((aliases[mode], mode) for mode in requested_modes)
        if "legacy" in requested_modes:
            candidates.append((area_dir / f"threshold_{area}.json", "legacy"))
    selected = next(
        ((candidate, mode) for candidate, mode in candidates
         if candidate.is_file()),
        None,
    )
    path, inferred_mode = selected if selected is not None else (None, None)
    if path is None:
        available = ", ".join(
            item.name for item in sorted(area_dir.glob("threshold_*.json"))
        )
        raise FileNotFoundError(
            f"Threshold config not found for strategy={strategy}, offset={offset}, "
            f"sigma={sigma}, quantile={quantile}, calibration_mode="
            f"{calibration_mode}. Expected one of: "
            f"{', '.join(mode_variant_names[mode] for mode in requested_modes)}. "
            f"Available: {available or 'none'}"
        )
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    configured_strategy = config.get("threshold_strategy")
    if configured_strategy and configured_strategy != strategy:
        raise ValueError(
            f"Requested threshold strategy {strategy!r}, but {path} contains "
            f"{configured_strategy!r}"
        )
    configured_variant = config.get("taas_variant", "canonical")
    if configured_variant != taas_variant:
        raise ValueError(
            f"Requested TAAS variant {taas_variant!r}, but {path} contains "
            f"{configured_variant!r}"
        )
    configured_mode = config.get("mode")
    if (
        calibration_mode != "auto"
        and configured_mode is not None
        and configured_mode != calibration_mode
    ):
        raise ValueError(
            f"Requested threshold calibration mode {calibration_mode!r}, but "
            f"{path} contains {configured_mode!r}"
        )
    requested = {"offset": int(offset), "sigma": float(sigma), "quantile": float(quantile)}
    actual = {
        "offset": int(config["offset"]),
        "sigma": float(config["sigma"]),
        "quantile": float(config["quantile"]),
    }
    mismatches = [
        key for key in requested
        if not np.isclose(actual[key], requested[key], rtol=0.0, atol=1e-12)
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: requested {requested[key]}, file has {actual[key]}"
            for key in mismatches
        )
        raise ValueError(f"Threshold TAAS parameters do not match {path}: {details}")
    return {
        "threshold": float(config["threshold"]),
        "offset": int(config["offset"]),
        "sigma": float(config["sigma"]),
        "quantile": float(config["quantile"]),
        "strategy": configured_strategy or strategy,
        "score_func": config.get("score_func", "unknown"),
        "taas_variant": configured_variant,
        "reconstruction_mode": config.get("reconstruction_mode", "legacy-unspecified"),
        "calibration_mode": configured_mode or (
            inferred_mode if inferred_mode != "legacy" else "legacy-unspecified"
        ),
        "path": path,
    }


def amplify_threshold_config(threshold_config, factor):
    """Return threshold metadata with calibrated and effective values."""
    factor = float(factor)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Threshold amplification factor must be finite and positive")
    config = dict(threshold_config)
    calibrated = float(config.get("calibrated_threshold", config["threshold"]))
    config["calibrated_threshold"] = calibrated
    config["threshold_amplification"] = factor
    config["threshold"] = calibrated * factor
    return config


def load_models(args, device):
    models = OrderedDict()
    for area in args.safety_areas:
        encoder = Encoder(z_size=args.latent_dims).to(device)
        decoder = Decoder(z_size=args.latent_dims).to(device)
        discriminator = Discriminator().to(device)
        optimizer_ed, optimizer_d = utmc.get_optimizers(
            encoder, decoder, discriminator, verbose=False
        )
        suffix = f"{area}_{args.latent_dims}"
        history, checkpoint_config = utmc.load_model(
            encoder, decoder, discriminator, optimizer_ed, optimizer_d,
            str(args.checkpoints), suffix, device=device, verbose=False,
            model_variant=args.model_variant,
        )
        if not history and checkpoint_config is None:
            raise RuntimeError(
                f"Checkpoint not found: {args.checkpoints / f'model_{suffix}.pt'}"
            )
        encoder.eval()
        decoder.eval()
        resolved_thresholds = getattr(args, "resolved_threshold_configs", {})
        threshold_config = resolved_thresholds.get(area)
        if threshold_config is None:
            threshold_config = load_threshold(
                args.threshold_dir,
                area,
                args.threshold_strategy,
                args.threshold_percentile,
                args.offset,
                args.sigma,
                args.quantile,
                args.taas_variant,
                getattr(args, "threshold_calibration_mode", "auto"),
            )
        else:
            threshold_config = dict(threshold_config)
        factor = getattr(args, "threshold_amplification_by_area", {}).get(area, 1.0)
        threshold_config = amplify_threshold_config(threshold_config, factor)
        models[area] = {
            "encoder": encoder,
            "decoder": decoder,
            "threshold": threshold_config,
        }
        print(f"[loaded] {area}: model_{suffix}.pt")
        print(
            f"[threshold] {area}: calibrated="
            f"{threshold_config['calibrated_threshold']:.6f} × "
            f"{threshold_config['threshold_amplification']:.3f} = "
            f"effective={threshold_config['threshold']:.6f} | "
            f"strategy={threshold_config['strategy']} | "
            f"score={threshold_config['score_func']} | "
            f"reconstruction={threshold_config['reconstruction_mode']} | "
            f"{threshold_config['path'].name}"
        )
    return models


def resize_for_model(image, target_size=128):
    """Resize exactly like the stretched safety-area crops used for training."""
    return cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)


def prepare_mask_geometry(mask, frame_shape):
    """Resize/threshold a static mask and cache its contours and bounding box."""
    height, width = frame_shape[:2]
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(binary > 0)
    if not len(xs) or not len(ys):
        raise ValueError("Safety-area mask is empty")
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return {
        "binary": binary,
        "contours": contours,
        "bbox": (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
    }


def crop_area(frame, mask, geometry=None):
    height, width = frame.shape[:2]
    geometry = geometry or prepare_mask_geometry(mask, (height, width))
    x1, y1, x2, y2 = geometry["bbox"]
    frame_crop = frame[y1:y2, x1:x2]
    mask_crop = geometry["binary"][y1:y2, x1:x2]
    return cv2.bitwise_and(frame_crop, frame_crop, mask=mask_crop)


def to_tensor(image, normalize, device):
    resized = resize_for_model(image)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return normalize(tensor).unsqueeze(0).to(device)


def normalize_model_input(tensor):
    """Match torchvision Normalize(mean=0.5, std=0.5) without importing it."""
    return (tensor - 0.5) / 0.5


def tensor_to_hwc(tensor):
    return (
        tensor.detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)
        * 0.5 + 0.5
    )


def distance_offset(
    image_a, image_b, offset, backend="numpy", variant="canonical"
):
    if variant == "minimization":
        delta = image_a - image_b
        aligned_distance = np.sqrt(
            np.einsum("ijk,ijk->ij", delta, delta, optimize=False)
        ).astype(np.float32)
        if backend == "cython":
            if minimization_offset_cython is None:
                raise RuntimeError(
                    "TAAS minimization requires the tass_cython_distance extension; "
                    "rebuild it with setup_taas_cython.py"
                )
            return minimization_offset_cython(
                np.ascontiguousarray(aligned_distance), offset
            )
        return minimum_filter(
            aligned_distance, size=2 * offset + 1,
            mode="constant", cval=np.inf,
        )
    if backend == "cython":
        return distance_offset_cython(
            np.ascontiguousarray(image_a, dtype=np.float32),
            np.ascontiguousarray(image_b, dtype=np.float32),
            offset,
        )
    height, width, _ = image_a.shape
    distance = np.full((height, width), np.inf, dtype=np.float32)
    for row_offset in range(-offset, offset + 1):
        for col_offset in range(-offset, offset + 1):
            a_r0, a_r1 = max(0, row_offset), min(height, height + row_offset)
            b_r0, b_r1 = max(0, -row_offset), min(height, height - row_offset)
            a_c0, a_c1 = max(0, col_offset), min(width, width + col_offset)
            b_c0, b_c1 = max(0, -col_offset), min(width, width - col_offset)
            delta = (
                image_a[a_r0:a_r1, a_c0:a_c1]
                - image_b[b_r0:b_r1, b_c0:b_c1]
            )
            # einsum avoids allocating delta ** 2 and is numerically equivalent.
            local = np.sqrt(
                np.einsum("ijk,ijk->ij", delta, delta, optimize=False)
            ).astype(np.float32)
            distance[a_r0:a_r1, a_c0:a_c1] = np.minimum(
                distance[a_r0:a_r1, a_c0:a_c1], local
            )
    return distance


def infer_crop(
    image, area, model, normalize, device, profiler=None, taas_backend="numpy"
):
    profiler = profiler or TimingProfiler(False)
    with profiler.measure("preprocess_to_tensor"):
        input_tensor = to_tensor(image, normalize, device)
    if profiler.enabled:
        synchronize_device(device)
    with profiler.measure("encoder_decoder"):
        with torch.no_grad():
            mean, _ = model["encoder"](input_tensor)
            reconstruction = model["decoder"](mean)
        if profiler.enabled:
            synchronize_device(device)
    with profiler.measure("tensor_to_numpy"):
        original = tensor_to_hwc(input_tensor.squeeze(0))
        reconstructed = tensor_to_hwc(reconstruction.squeeze(0))
    threshold_config = model["threshold"]
    with profiler.measure("taas_offset_distance"):
        distance = distance_offset(
            original, reconstructed, threshold_config["offset"], taas_backend,
            threshold_config["taas_variant"],
        )
    with profiler.measure("taas_gaussian_filter"):
        if threshold_config["sigma"] > 0:
            distance = gaussian_filter(distance, sigma=threshold_config["sigma"])
    with profiler.measure("taas_quantile"):
        score = float(np.quantile(distance, threshold_config["quantile"]))
    threshold = threshold_config["threshold"]
    score_prefix = (
        "TAAS" if threshold_config["taas_variant"] == "canonical"
        else "TAAS_RESIDUAL_MIN"
    )
    inference_score_func = (
        f"{score_prefix}_OFF{threshold_config['offset']}-s_{threshold_config['sigma']}"
        f"-q_{threshold_config['quantile']}"
    )
    normalized = score / threshold
    with profiler.measure("visual_artifacts"):
        original_bgr = (original[..., ::-1] * 255).clip(0, 255).astype(np.uint8)
        reconstructed_bgr = (
            reconstructed[..., ::-1] * 255
        ).clip(0, 255).astype(np.uint8)
        heat = np.clip(distance / max(2.0 * threshold, 1e-6), 0.0, 1.0)
        anomaly_rgb = (colormaps["Reds"](heat)[..., :3] * 255).astype(np.uint8)
        anomaly_bgr = cv2.cvtColor(anomaly_rgb, cv2.COLOR_RGB2BGR)
    return {
        "safety_area": area,
        "anomaly_score": score,
        "threshold": threshold,
        "calibrated_threshold": threshold_config.get(
            "calibrated_threshold", threshold
        ),
        "threshold_amplification": threshold_config.get(
            "threshold_amplification", 1.0
        ),
        "normalized_score": normalized,
        "is_anomalous": normalized > 1.0,
        "threshold_strategy": threshold_config["strategy"],
        # Keep score_func for compatibility with existing score CSV consumers.
        "score_func": threshold_config["score_func"],
        "calibration_score_func": threshold_config["score_func"],
        "inference_score_func": inference_score_func,
        "inference_score_backend": (
            f"cython:{CYTHON_TAAS_MODULE}" if taas_backend == "cython"
            else taas_backend
        ),
        "reconstruction_mode": threshold_config["reconstruction_mode"],
        "offset": threshold_config["offset"],
        "sigma": threshold_config["sigma"],
        "quantile": threshold_config["quantile"],
        "taas_variant": threshold_config["taas_variant"],
        # "threshold_file": threshold_config["path"].name,
        "original_bgr": original_bgr,
        "reconstructed_bgr": reconstructed_bgr,
        "anomaly_bgr": anomaly_bgr,
    }


def apply_rolling_policy(result, score_window, policy, window_size):
    """Apply temporal stabilization and update the score used for detection."""
    instantaneous_score = float(result["anomaly_score"])
    instantaneous_normalized = float(result["normalized_score"])
    score_window.append(instantaneous_score)
    values = np.asarray(
        [instantaneous_score] if policy == "none" else score_window,
        dtype=np.float64,
    )
    aggregators = {
        "none": lambda array: array[-1],
        "mean": np.mean,
        "min": np.min,
        "max": np.max,
    }
    stabilized_score = float(aggregators[policy](values))
    stabilized_normalized = stabilized_score / float(result["threshold"])
    result.update({
        "instantaneous_anomaly_score": instantaneous_score,
        "instantaneous_normalized_score": instantaneous_normalized,
        "anomaly_score": stabilized_score,
        "normalized_score": stabilized_normalized,
        "is_anomalous": stabilized_normalized > 1.0,
        "rolling_policy": policy,
        "rolling_window": 1 if policy == "none" else int(window_size),
        "rolling_count": len(values),
    })
    return result


def image_paths(root):
    if root.is_file() and root.suffix.lower() == ".csv":
        # R2AD virtual split (train/val/test.csv): score exactly the same frames.
        with root.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if "source" not in (reader.fieldnames or []):
                raise ValueError(f"Split CSV requires a 'source' column: {root}")
            paths = [Path(row["source"]).expanduser() for row in reader]
        return [p if p.is_absolute() else (root.parent / p).resolve() for p in paths]
    if root.is_file():
        if root.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image file: {root}")
        return [root]
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def sampled_total(frame_count, args):
    remaining = max(0, int(frame_count) - args.skip_first)
    total = (remaining + args.frame_stride - 1) // args.frame_stride
    return min(total, args.max_frames) if args.max_frames else total


def rosbag_topic_total(args):
    bag_dir = args.input if args.input.is_dir() else args.input.parent
    metadata_path = bag_dir / "metadata.yaml"
    if not metadata_path.is_file():
        return args.max_frames
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = yaml.safe_load(stream) or {}
    bag_info = metadata.get("rosbag2_bagfile_information") or {}
    for entry in bag_info.get("topics_with_message_count") or []:
        topic = (entry.get("topic_metadata") or {}).get("name")
        if topic == args.topic:
            return sampled_total(entry.get("message_count", 0), args)
    return args.max_frames


def input_progress_total(args):
    """Return an accurate tqdm total for bounded and complete input runs."""
    if args.input_type == "rosbag":
        return rosbag_topic_total(args)
    if args.input_type == "frames":
        return sampled_total(len(image_paths(args.input)), args)
    if args.input_type == "video":
        capture = cv2.VideoCapture(str(args.input))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        return sampled_total(count, args) if count > 0 else args.max_frames
    if args.input_type == "cropped":
        counts = []
        for area in args.safety_areas:
            area_root = args.input / area if (args.input / area).is_dir() else args.input
            counts.append(len(image_paths(area_root)[args.skip_first::args.frame_stride]))
        total = min(counts) if counts else 0
        return min(total, args.max_frames) if args.max_frames else total
    return args.max_frames


def iter_cropped(args):
    has_area_directories = all((args.input / area).is_dir() for area in args.safety_areas)
    if len(args.safety_areas) > 1 and not has_area_directories:
        raise ValueError(
            "Cropped input with multiple safety areas must contain one directory "
            "per area. Select a single area for a directory of crops."
        )
    for area in args.safety_areas:
        area_root = args.input / area if (args.input / area).is_dir() else args.input
        paths = image_paths(area_root)
        if not paths:
            raise FileNotFoundError(f"No images found for {area}: {area_root}")
        selected_paths = paths[args.skip_first::args.frame_stride]
        if args.max_frames:
            selected_paths = selected_paths[:args.max_frames]
        for path in selected_paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"[warning] skipped unreadable image: {path}")
                continue
            yield str(path), area, image



def iter_cropped_groups(args):
    """Yield one sorted crop per area for a combined dashboard frame."""
    paths_by_area = OrderedDict()
    for area in args.safety_areas:
        area_root = args.input / area if (args.input / area).is_dir() else args.input
        paths = image_paths(area_root)[args.skip_first::args.frame_stride]
        if not paths:
            raise FileNotFoundError(f"No images found for {area}: {area_root}")
        paths_by_area[area] = paths
    group_count = min(len(paths) for paths in paths_by_area.values())
    if args.max_frames:
        group_count = min(group_count, args.max_frames)
    for index in range(group_count):
        crops = OrderedDict()
        source_paths = OrderedDict()
        for area, paths in paths_by_area.items():
            path = paths[index]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot read cropped image: {path}")
            crops[area] = image
            source_paths[area] = str(path)
        yield f"combined_{index:06d}", crops, source_paths


def area_grid(images, results=None):
    """Arrange all selected safety-area images in a labelled 2x2 grid."""
    canvas = np.zeros((540, 960, 3), dtype=np.uint8)
    positions = ((0, 0), (480, 0), (0, 270), (480, 270))
    for (area, image), (x, y) in zip(images.items(), positions):
        tile = fit_image(image, 480, 270, (0, 0, 0))
        result = results.get(area) if results else None
        color = (0, 0, 255) if result and result["is_anomalous"] else (0, 220, 0)
        label = area
        if result:
            status = "UNEXPECTED" if result["is_anomalous"] else "normal"
            label = f"{area}  {status}: {result['normalized_score']:.2f}x"
        cv2.rectangle(tile, (0, 0), (480, 34), (20, 20, 20), -1)
        cv2.putText(
            tile, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, color, 2, cv2.LINE_AA,
        )
        canvas[y:y + 270, x:x + 480] = tile
    return canvas

def iter_frames(args):
    paths = image_paths(args.input)
    if not paths:
        raise FileNotFoundError(f"No images found: {args.input}")
    for index, path in enumerate(paths):
        if index < args.skip_first or (index - args.skip_first) % args.frame_stride:
            continue
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is not None:
            yield str(path), frame


def iter_video(args):
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input}")
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= args.skip_first and (index - args.skip_first) % args.frame_stride == 0:
                yield f"{args.input}#frame={index}", frame
            index += 1
    finally:
        capture.release()



def decode_cdr_compressed_image(serialized):
    """Extract JPEG/PNG bytes from a ROS 2 CDR CompressedImage message."""
    import struct

    data = memoryview(serialized)
    if len(data) < 16:
        raise ValueError("CompressedImage CDR payload is too short")
    little_endian = data[1] == 1
    byte_order = "<" if little_endian else ">"
    offset = 4

    def align(alignment):
        nonlocal offset
        relative = offset - 4
        offset = 4 + ((relative + alignment - 1) // alignment) * alignment

    def uint32():
        nonlocal offset
        align(4)
        value = struct.unpack_from(byte_order + "I", data, offset)[0]
        offset += 4
        return value

    # std_msgs/Header.stamp: int32 sec + uint32 nanosec
    align(4)
    offset += 8
    # std_msgs/Header.frame_id and sensor_msgs/CompressedImage.format strings.
    for _ in range(2):
        length = uint32()
        if offset + length > len(data):
            raise ValueError("Invalid CDR string length in CompressedImage")
        offset += length
    encoded_length = uint32()
    if offset + encoded_length > len(data):
        raise ValueError("Invalid image-data length in CompressedImage")
    return np.frombuffer(data[offset:offset + encoded_length], dtype=np.uint8)


def mcap_file_from_input(input_path):
    if input_path.is_file():
        return input_path
    files = sorted(input_path.glob("*.mcap"))
    if len(files) != 1:
        raise ValueError(
            f"Expected one .mcap file in {input_path}, found {len(files)}"
        )
    return files[0]


def iter_mcap_without_ros(args):
    try:
        from mcap.reader import make_reader
    except ImportError as error:
        raise RuntimeError(
            "ROS 2 modules are unavailable. Install the lightweight fallback "
            "with: python -m pip install mcap"
        ) from error

    mcap_path = mcap_file_from_input(args.input)
    with mcap_path.open("rb") as stream:
        reader = make_reader(stream)
        index = 0
        found_topic = False
        for _, channel, message in reader.iter_messages(topics=[args.topic]):
            found_topic = True
            if index >= args.skip_first and (index - args.skip_first) % args.frame_stride == 0:
                encoded = decode_cdr_compressed_image(message.data)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is None:
                    raise RuntimeError(
                        f"Could not decode compressed frame at {message.log_time}"
                    )
                label = args.scenario_id or args.input.name
                yield f"scenario={label}#timestamp={message.log_time}", frame
            index += 1
        if not found_topic:
            raise ValueError(f"Image topic {args.topic!r} not found in {mcap_path}")

def iter_rosbag(args):
    """Read ROS 2 image messages, decoding compressed images without CvBridge."""
    try:
        from rclpy.serialization import deserialize_message
        from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
        from sensor_msgs.msg import CompressedImage, Image
    except ImportError:
        yield from iter_mcap_without_ros(args)
        return
    image_types = {
        "sensor_msgs/msg/CompressedImage": CompressedImage,
        "sensor_msgs/msg/Image": Image,
    }
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(args.input), storage_id="mcap"),
        ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        ),
    )
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    message_type = topic_types.get(args.topic)
    if message_type not in image_types:
        available = sorted(
            topic for topic, kind in topic_types.items() if kind in image_types
        )
        raise ValueError(
            f"Image topic {args.topic!r} not found. Available: {', '.join(available)}"
        )

    bridge = None
    if message_type == "sensor_msgs/msg/Image":
        try:
            from cv_bridge import CvBridge
        except ImportError as error:
            raise RuntimeError(
                "Raw sensor_msgs/Image decoding requires cv_bridge; compressed "
                "image bags do not."
            ) from error
        bridge = CvBridge()

    index = 0
    while reader.has_next():
        topic, serialized, timestamp = reader.read_next()
        if topic != args.topic:
            continue
        if index >= args.skip_first and (index - args.skip_first) % args.frame_stride == 0:
            message = deserialize_message(serialized, image_types[message_type])
            if message_type == "sensor_msgs/msg/CompressedImage":
                frame = cv2.imdecode(
                    np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR
                )
            else:
                frame = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            if frame is None:
                raise RuntimeError(
                    f"Decoded an empty image at rosbag timestamp {timestamp}"
                )
            label = args.scenario_id or args.input.name
            yield f"scenario={label}#timestamp={timestamp}", frame
        index += 1



def public_result(result):
    """Drop image arrays before writing a result to CSV."""
    public = {
        key: result[key] for key in (
            "safety_area", "anomaly_score", "threshold",
            "normalized_score", "is_anomalous",
            "threshold_strategy", "score_func", "reconstruction_mode",
            "offset", "sigma", "quantile",
        )
    }
    public["calibrated_threshold"] = result.get(
        "calibrated_threshold", result["threshold"]
    )
    public["threshold_amplification"] = result.get(
        "threshold_amplification", 1.0
    )
    public["calibration_score_func"] = result.get(
        "calibration_score_func", result["score_func"]
    )
    public["inference_score_func"] = result.get(
        "inference_score_func", result["score_func"]
    )
    public["inference_score_backend"] = result.get(
        "inference_score_backend", "numpy"
    )
    public["taas_variant"] = result.get("taas_variant", "canonical")
    public["instantaneous_anomaly_score"] = result.get(
        "instantaneous_anomaly_score", result["anomaly_score"]
    )
    public["instantaneous_normalized_score"] = result.get(
        "instantaneous_normalized_score", result["normalized_score"]
    )
    public["rolling_policy"] = result.get("rolling_policy", "none")
    public["rolling_window"] = result.get("rolling_window", 1)
    public["rolling_count"] = result.get("rolling_count", 1)
    if "threshold_file" in result:
        public["threshold_file"] = result["threshold_file"]
    return public


def annotate_full_frame(frame, masks, results, mask_geometries=None):
    """Draw each safety-area boundary, status, and normalized score."""
    output = frame.copy()
    height, width = output.shape[:2]
    for area, result in results.items():
        geometry = (
            mask_geometries[area] if mask_geometries
            else prepare_mask_geometry(masks[area], (height, width))
        )
        contours = geometry["contours"]
        color = (0, 0, 255) if result["is_anomalous"] else (0, 220, 0)
        cv2.drawContours(output, contours, -1, color, 3)
        if contours:
            x, y, _, _ = cv2.boundingRect(np.vstack(contours))
            status = "UNEXPECTED" if result["is_anomalous"] else "normal"
            label = f"{area} {status}: {result['normalized_score']:.2f}x"
            cv2.putText(
                output, label, (x, max(28, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA,
            )
    return output

def fit_image(image, width, height, background=(0, 0, 0)):
    canvas = np.full((height, width, 3), background, dtype=np.uint8)
    source_h, source_w = image.shape[:2]
    scale = min(width / source_w, height / source_h)
    new_w = max(1, int(source_w * scale))
    new_h = max(1, int(source_h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x_offset = (width - new_w) // 2
    y_offset = (height - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas


def paste_patch(canvas, patch, mask, geometry=None):
    """Project a stretched model patch back into its safety-area bounding box."""
    height, width = canvas.shape[:2]
    geometry = geometry or prepare_mask_geometry(mask, (height, width))
    binary = geometry["binary"]
    x1, y1, x2_exclusive, y2_exclusive = geometry["bbox"]
    x2, y2 = x2_exclusive - 1, y2_exclusive - 1
    crop_width = x2_exclusive - x1
    crop_height = y2_exclusive - y1

    resized = cv2.resize(
        patch, (crop_width, crop_height), interpolation=cv2.INTER_AREA
    )
    region_mask = binary[y1:y2 + 1, x1:x2 + 1, None] > 0
    target = canvas[y1:y2 + 1, x1:x2 + 1]
    canvas[y1:y2 + 1, x1:x2 + 1] = np.where(region_mask, resized, target)


def compact_sample_name(sample_id):
    """Remove directory components while retaining frame/timestamp information."""
    parts = []
    for part in str(sample_id).split("#"):
        if "=" in part:
            key, value = part.split("=", 1)
            parts.append(f"{key}={Path(value).name}")
        else:
            parts.append(Path(part).name)
    return "#".join(parts)


def make_advis_dashboard(
    frame, masks, results, sample_id, cropped_area=None,
    add_score_name=False, add_fps_details=False, processing_fps=None,
    output_fps=None, mask_geometries=None,
):
    """Create the four-panel ADVIS dashboard used by the Zenoh viewer."""
    width, height, padding = 1600, 1000, 16
    canvas = np.full((height, width, 3), 235, dtype=np.uint8)
    panel_w = (width - 3 * padding) // 2
    panel_h = (height - 3 * padding) // 2
    boxes = (
        (padding, padding, padding + panel_w, padding + panel_h),
        (2 * padding + panel_w, padding, width - padding, padding + panel_h),
        (padding, 2 * padding + panel_h, padding + panel_w, height - padding),
        (2 * padding + panel_w, 2 * padding + panel_h, width - padding, height - padding),
    )
    titles = ("Input View", "Unexpected Situations View", "AI View", "Details")
    inner_boxes = []
    for title, (x1, y1, x2, y2) in zip(titles, boxes):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (45, 45, 45), 1)
        cv2.putText(
            canvas, title, (x1 + 12, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (20, 20, 20), 2, cv2.LINE_AA,
        )
        inner_boxes.append((x1 + 12, y1 + 42, x2 - 12, y2 - 12))

    if cropped_area is not None:
        input_view = area_grid(frame, results)
        anomaly_view = area_grid(
            OrderedDict((area, result["anomaly_bgr"]) for area, result in results.items()),
            results,
        )
        ai_view = area_grid(
            OrderedDict(
                (area, result["reconstructed_bgr"])
                for area, result in results.items()
            ),
            results,
        )
    else:
        input_view = annotate_full_frame(
            frame, masks, results, mask_geometries
        )
        anomaly_view = np.full_like(frame, 255)
        ai_view = np.zeros_like(frame)
        for area, result in results.items():
            geometry = mask_geometries.get(area) if mask_geometries else None
            paste_patch(anomaly_view, result["anomaly_bgr"], masks[area], geometry)
            paste_patch(ai_view, result["reconstructed_bgr"], masks[area], geometry)
        anomaly_view = annotate_full_frame(
            anomaly_view, masks, results, mask_geometries
        )
        ai_view = annotate_full_frame(ai_view, masks, results, mask_geometries)

    for image, box, background in (
        (input_view, inner_boxes[0], (0, 0, 0)),
        (anomaly_view, inner_boxes[1], (255, 255, 255)),
        (ai_view, inner_boxes[2], (0, 0, 0)),
    ):
        x1, y1, x2, y2 = box
        canvas[y1:y2, x1:x2] = fit_image(image, x2 - x1, y2 - y1, background)

    x1, y1, x2, y2 = inner_boxes[3]
    details = canvas[y1:y2, x1:x2]
    details[:] = (245, 245, 245)
    cv2.line(details, (20, 24), (details.shape[1] - 20, 24), (40, 40, 40), 2)
    cv2.putText(
        details, f"Sample: {compact_sample_name(sample_id)[:75]}", (25, 58),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA,
    )
    headers = ("Safety Area", "RawVal", "Threshold", "Score", "Status")
    columns = (25, 230, 345, 475, 590)
    y = 105
    for column, header in zip(columns, headers):
        cv2.putText(
            details, header, (column, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.58, (25, 25, 25), 2, cv2.LINE_AA,
        )
    y += 20
    cv2.line(details, (20, y), (details.shape[1] - 20, y), (80, 80, 80), 1)
    y += 38
    display_names = {
        "PLeft": "Pallet Left", "PRight": "Pallet Right",
        "RoboArm": "Robo Arm", "ConvBelt": "Conveyor Belt",
    }
    for area, result in results.items():
        status = "UNEXPECTED" if result["is_anomalous"] else "normal"
        color = (0, 0, 210) if result["is_anomalous"] else (0, 145, 0)
        values = (
            display_names.get(area, area),
            f"{result['anomaly_score']:.3f}",
            f"{result['threshold']:.3f}",
            f"{result['normalized_score']:.3f}",
            status,
        )
        for index, (column, value) in enumerate(zip(columns, values)):
            cv2.putText(
                details, value, (column, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.56, color if index >= 3 else (35, 35, 35),
                2 if index >= 3 else 1, cv2.LINE_AA,
            )
        y += 20
        cv2.line(details, (20, y), (details.shape[1] - 20, y), (150, 150, 150), 1)
        y += 38
    footer_lines = []
    if add_score_name and results:
        calibration = ", ".join(dict.fromkeys(
            str(result.get("calibration_score_func", result.get("score_func", "unknown")))
            for result in results.values()
        ))
        inference = ", ".join(dict.fromkeys(
            f"{result.get('inference_score_func', 'unknown')} "
            f"[{result.get('inference_score_backend', 'numpy')}]"
            for result in results.values()
        ))
        footer_lines.append(
            f"Tau score: {calibration}  |  Inference score: {inference}"
        )
    if add_fps_details:
        measured = "warming up" if processing_fps is None else f"{processing_fps:.2f} fps"
        footer_lines.append(
            f"Average processing: {measured}  |  Output video: {output_fps:.2f} fps"
        )
    if results:
        first_result = next(iter(results.values()))
        rolling_policy = first_result.get("rolling_policy", "none")
        if rolling_policy == "none":
            footer_lines.append("Temporal stabilization: none")
        else:
            footer_lines.append(
                f"Temporal stabilization: rolling {rolling_policy}, "
                f"window={first_result.get('rolling_window', 1)}, "
                f"available={first_result.get('rolling_count', 1)}"
            )
        if any(
            not np.isclose(result.get("threshold_amplification", 1.0), 1.0)
            for result in results.values()
        ):
            amplification = ", ".join(
                f"{area} {result.get('threshold_amplification', 1.0):.2f}x"
                for area, result in results.items()
            )
            footer_lines.append(f"Threshold amplification: {amplification}")
    if footer_lines:
        footer_y = details.shape[0] - 20 * len(footer_lines) - 8
        for line in footer_lines:
            cv2.putText(
                details, line[:100], (25, footer_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (35, 35, 35), 1, cv2.LINE_AA,
            )
            footer_y += 20
    return canvas

def render_dashboard(visual, histories, latest, sample_id, final=False):
    """Render a fixed-size frame with detections and per-area timelines."""
    canvas = np.full((720, 1280, 3), 18, dtype=np.uint8)
    if visual is not None:
        view = cv2.resize(visual, (1240, 400), interpolation=cv2.INTER_AREA)
        canvas[42:442, 20:1260] = view
    heading = "Final detection timeline" if final else str(sample_id)
    cv2.putText(
        canvas, heading[:110], (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.72, (245, 245, 245), 2, cv2.LINE_AA,
    )

    areas = list(histories)
    panel_top, panel_bottom = (70, 700) if final else (458, 700)
    row_height = max(52, (panel_bottom - panel_top) // max(1, len(areas)))
    chart_left, chart_right = 235, 1245
    for row, area in enumerate(areas):
        y_top = panel_top + row * row_height
        y_bottom = min(panel_bottom, y_top + row_height - 8)
        values = list(histories[area])
        current = latest.get(area)
        color = (0, 0, 255) if current and current["is_anomalous"] else (0, 220, 0)
        label = area
        if current:
            label += (
                f"  score={current['anomaly_score']:.4f}  "
                f"norm={current['normalized_score']:.2f}x"
            )
        cv2.putText(
            canvas, label, (20, y_top + 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.52, color, 1, cv2.LINE_AA,
        )
        threshold_y = int(y_bottom - (1.0 / 2.5) * (y_bottom - y_top))
        cv2.line(
            canvas, (chart_left, threshold_y), (chart_right, threshold_y),
            (80, 80, 230), 1, cv2.LINE_AA,
        )
        if len(values) >= 2:
            clipped = np.clip(np.asarray(values, dtype=np.float32), 0.0, 2.5)
            xs = np.linspace(chart_left, chart_right, len(clipped)).astype(np.int32)
            ys = (
                y_bottom - clipped / 2.5 * max(1, y_bottom - y_top)
            ).astype(np.int32)
            points = np.column_stack((xs, ys)).reshape(-1, 1, 2)
            cv2.polylines(canvas, [points], False, (255, 190, 40), 2, cv2.LINE_AA)
        cv2.rectangle(
            canvas, (chart_left, y_top), (chart_right, y_bottom),
            (90, 90, 90), 1,
        )
    return canvas


class VideoOutput:
    def __init__(self, path, fps):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps
        self.writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1600, 1000)
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {path}")

    def write(self, frame):
        if frame.shape[:2] != (1000, 1600):
            frame = cv2.resize(frame, (1600, 1000), interpolation=cv2.INTER_AREA)
        self.writer.write(frame)

    def close(self):
        self.writer.release()

def main():
    args = load_settings(parse_args())
    args.taas_backend = resolve_taas_backend(args.taas_backend)
    if args.cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[device] {device}")
    print(f"[input] {args.input_type}: {args.input}")
    print(f"[checkpoints] {args.checkpoints}")
    print(f"[output mode] {'CSV + videos' if args.save_video else 'scores CSV only'}")
    backend_details = (
        f" ({CYTHON_TAAS_MODULE})" if args.taas_backend == "cython" else ""
    )
    print(f"[TAAS backend] {args.taas_backend}{backend_details}")
    print(f"[TAAS variant] {args.taas_variant}")
    print(
        f"[rolling] policy={args.rolling} | "
        f"window={args.rolling_window if args.rolling != 'none' else 1}"
    )
    models = load_models(args, device)
    profiler = TimingProfiler(args.profile_timing)
    normalize = normalize_model_input
    masks = None
    mask_geometries = None
    if args.input_type != "cropped":
        masks = parse_masks(args.mask, args.safety_areas, args.config_masks_dir)

    histories = OrderedDict(
        (area, deque(maxlen=args.timeline_history)) for area in args.safety_areas
    )
    score_windows = OrderedDict(
        (area, deque(maxlen=args.rolling_window)) for area in args.safety_areas
    )
    latest = OrderedDict()
    rows = []
    processed_frames = 0
    processing_started = time.perf_counter()
    video = VideoOutput(args.output_video, args.output_fps) if args.save_video else None
    timeline_video = (
        VideoOutput(args.timeline_video, args.output_fps) if args.save_video else None
    )
    try:
        if args.input_type == "cropped":
            print('-'*80)
            progress = tqdm(
                iter_cropped_groups(args), total=input_progress_total(args),
                desc="Offline inference [cropped]", unit="combined frame",
                dynamic_ncols=True,
            )
            previous_finished = time.perf_counter()
            for sample_id, crops, source_paths in progress:
                profiler.record("input_decode", time.perf_counter() - previous_finished)
                frame_results = OrderedDict()
                for area, crop in crops.items():
                    result = infer_crop(
                        crop, area, models[area], normalize, device, profiler,
                        args.taas_backend,
                    )
                    with profiler.measure("rolling_policy"):
                        apply_rolling_policy(
                            result, score_windows[area], args.rolling,
                            args.rolling_window,
                        )
                    rows.append({
                        "sample_id": source_paths[area],
                        **public_result(result),
                    })
                    histories[area].append(float(result["normalized_score"]))
                    latest[area] = result
                    frame_results[area] = result
                status_text = ", ".join(
                    f"{area}={result['normalized_score']:.2f}x"
                    for area, result in frame_results.items()
                )
                progress.set_postfix_str(status_text)
                if args.save_video:
                    processed_frames += 1
                    processing_fps = processed_frames / max(
                        time.perf_counter() - processing_started, 1e-9
                    )
                    with profiler.measure("dashboard_render"):
                        dashboard = make_advis_dashboard(
                            crops, None, frame_results, sample_id, cropped_area="ALL",
                            add_score_name=args.add_score_name,
                            add_fps_details=args.add_fps_details,
                            processing_fps=processing_fps,
                            output_fps=args.output_fps,
                        )
                    with profiler.measure("detection_video_write"):
                        video.write(dashboard)
                    with profiler.measure("timeline_render"):
                        timeline_frame = render_dashboard(
                            None, histories, latest, sample_id, final=True
                        )
                    with profiler.measure("timeline_video_write"):
                        timeline_video.write(timeline_frame)
                profiler.source_frames += 1
                previous_finished = time.perf_counter()
        else:
            factories = {
                "frames": iter_frames,
                "video": iter_video,
                "rosbag": iter_rosbag,
            }
            print('-'*80)
            progress = tqdm(
                factories[args.input_type](args), total=input_progress_total(args),
                desc=f"Offline inference [{args.input_type}]", unit="frame",
                dynamic_ncols=True,
            )
            previous_finished = time.perf_counter()
            for sample_id, frame in progress:
                profiler.record("input_decode", time.perf_counter() - previous_finished)
                if mask_geometries is None:
                    with profiler.measure("mask_prepare_once"):
                        mask_geometries = OrderedDict(
                            (area, prepare_mask_geometry(masks[area], frame.shape))
                            for area in args.safety_areas
                        )
                frame_results = OrderedDict()
                for area in args.safety_areas:
                    with profiler.measure("mask_crop"):
                        crop = crop_area(
                            frame, masks[area], mask_geometries[area]
                        )
                    result = infer_crop(
                        crop, area, models[area], normalize, device, profiler,
                        args.taas_backend,
                    )
                    with profiler.measure("rolling_policy"):
                        apply_rolling_policy(
                            result, score_windows[area], args.rolling,
                            args.rolling_window,
                        )
                    rows.append({"sample_id": sample_id, **public_result(result)})
                    histories[area].append(float(result["normalized_score"]))
                    latest[area] = result
                    frame_results[area] = result
                status_text = ", ".join(
                    f"{area}={result['normalized_score']:.2f}x"
                    for area, result in frame_results.items()
                )
                progress.set_postfix_str(status_text)
                if args.save_video:
                    next_count = processed_frames + 1
                    processing_fps = next_count / max(
                        time.perf_counter() - processing_started, 1e-9
                    )
                    with profiler.measure("dashboard_render"):
                        dashboard = make_advis_dashboard(
                            frame, masks, frame_results, sample_id,
                            add_score_name=args.add_score_name,
                            add_fps_details=args.add_fps_details,
                            processing_fps=processing_fps,
                            output_fps=args.output_fps,
                            mask_geometries=mask_geometries,
                        )
                    with profiler.measure("detection_video_write"):
                        video.write(dashboard)
                    with profiler.measure("timeline_render"):
                        timeline_frame = render_dashboard(
                            None, histories, latest, sample_id, final=True
                        )
                    with profiler.measure("timeline_video_write"):
                        timeline_video.write(timeline_frame)
                processed_frames += 1
                profiler.source_frames += 1
                previous_finished = time.perf_counter()
                if args.max_frames and processed_frames >= args.max_frames:
                    break

        if args.save_video:
            final_timeline = render_dashboard(
                None, histories, latest, "Final detection timeline", final=True
            )
            args.timeline_png.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.timeline_png), final_timeline):
                raise RuntimeError(f"Cannot save timeline image: {args.timeline_png}")
    finally:
        if video is not None:
            video.close()
        if timeline_video is not None:
            timeline_video.close()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "sample_id", "safety_area", "anomaly_score", "threshold",
        "calibrated_threshold", "threshold_amplification",
        "normalized_score", "is_anomalous",
        "instantaneous_anomaly_score", "instantaneous_normalized_score",
        "rolling_policy", "rolling_window", "rolling_count",
        "threshold_strategy", "score_func", "calibration_score_func",
        "inference_score_func", "inference_score_backend", "reconstruction_mode",
        "offset", "sigma", "quantile", "taas_variant",
    )
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[save] {len(rows):,} area results -> {args.output_csv}")
    if args.save_video:
        print(f"[save] detection video -> {args.output_video}")
        print(f"[save] timeline video -> {args.timeline_video}")
        print(f"[save] final timeline -> {args.timeline_png}")
    profiler.report()


if __name__ == "__main__":
    main()
