#!/usr/bin/env python
"""Render local runs' predictions for side-by-side browsing in Label Studio.

Rebuilds each finished run from its results JSON and ``.final.pt`` weights, proves the
rebuild is faithful (same classes and point counts, weights loaded, stored confusion matrix
reproduced), predicts every val image, then writes:

- ``points.parquet``: one row per labelled point with each model's prediction
- ``per_image.parquet``: per-photo fields for filtering and sorting
- ``maps/<run>/s<source>/<image>.png``: predicted class maps (uint8 class ids)
- ``panels/``: JPEG views (photo + labelled points, per-model class and category views
  with correctness dots, legend strip, composite)
- ``tasks.json`` + ``label_config.xml`` + ``README.md`` for Label Studio

Outputs live under ``<data>/label_studio_viewer/<set>/`` (``<data>`` = the parent of the
runs' ``--root``), which must be Label Studio's local-files document root parent.

Example::

    uv run python scripts/diagnostics/render_predictions.py --set lora-vs-focal \\
        --run lora=20261017_221726 --run focal=20261017_224513
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_train_coralnet as runner  # noqa: E402

from mermaidseg.visualization import blend, category_palette, class_palette  # noqa: E402

DEFAULT_RUNS_DIR = Path("data/local_runs")
DISPLAY_LONG_SIDE = 1024
JPEG_QUALITY = 88
OVERLAY_ALPHA = 0.5
RUN_LABEL = re.compile(r"^[a-z][a-z0-9_]*$")
SET_NAME = re.compile(r"^[a-z0-9_-]+$")
CORRECTNESS_COLORS = {"exact": (0, 200, 0), "partial": (255, 176, 0), "wrong": (230, 0, 0)}


# --------------------------------------------------------------------------- run loading


def load_run(stamp: str, runs_dir: Path) -> dict[str, Any]:
    path = runs_dir / f"local-coralnet-{stamp}.json"
    run = json.loads(path.read_text())
    run["_stamp"], run["_weights"] = stamp, runs_dir / f"local-coralnet-{stamp}.final.pt"
    return run


def run_args(run: dict[str, Any]) -> argparse.Namespace:
    """The run's CLI args: current parser defaults overlaid with the saved values."""
    args = runner.build_parser().parse_args([])
    args.min_image_side = 0  # runs saved before the size filter kept every image
    for key, value in run["args"].items():
        setattr(args, key, value)
    args.root, args.out = runner.as_roots(args.root), Path(args.out)
    return args


def comparability_key(run: dict[str, Any]) -> tuple:
    """What must match for runs to share one val set (the per-epoch sample size
    doesn't)."""
    a = run["args"]
    split = a["val_fraction"] if a["val_mode"] != "source" else tuple(a["val_sources"])
    return (
        a["val_mode"],
        split,
        a["seed"],
        a.get("max_val_images"),
        a.get("min_image_side", 0),
        tuple(str(r.resolve()) for r in runner.as_roots(a["root"])),
        a["config_data"],
        json.dumps(run["target_id2label"], sort_keys=True),
    )


def check_comparable(runs: dict[str, dict[str, Any]]) -> None:
    keys = {label: comparability_key(run) for label, run in runs.items()}
    if len(set(keys.values())) > 1:
        detail = "\n".join(f"  {label}: {key[:5]}" for label, key in keys.items())
        raise SystemExit(f"Runs don't share a val set; render them as separate sets:\n{detail}")


# --------------------------------------------------------------------------- faithful rebuild


def assert_registry_matches(setup: runner.RunSetup, run: dict[str, Any]) -> None:
    """Same class list and same per-class point counts as when the run was trained.

    Point counts also catch label-mapping drift (the MERMAID API mapping can change).
    """
    rebuilt = {0: "background", **setup.registry.target_id2label}
    saved = {int(k): v for k, v in run["target_id2label"].items()}
    if rebuilt != saved:
        raise RuntimeError(f"{run['_stamp']}: rebuilt class list differs from the run's")
    for split, counts in run["points_per_class"].items():
        if not np.array_equal(np.asarray(counts), setup.points_per_class[split]):
            raise RuntimeError(
                f"{run['_stamp']}: {split} points per class differ from the run's "
                "(label mapping or split changed since training)"
            )


def load_trainable_weights(model: torch.nn.Module, path: Path) -> dict[str, torch.Tensor]:
    """Load a trainable-only checkpoint and prove every trained tensor landed.

    A silently unloaded LoRA adapter keeps its zero-initialised ``lora_B`` and turns the
    model into a frozen probe, so values and non-zero adapters are checked explicitly.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    result = model.load_state_dict(state, strict=False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    if result.unexpected_keys:
        raise RuntimeError(f"{path.name}: unexpected keys {result.unexpected_keys[:5]}")
    if set(state) != trainable:
        missing, extra = sorted(trainable - set(state)), sorted(set(state) - trainable)
        raise RuntimeError(
            f"{path.name}: trainable mismatch, missing {missing[:3]} extra {extra[:3]}"
        )
    current = model.state_dict()
    for key, value in state.items():
        if not torch.equal(current[key].cpu(), value):
            raise RuntimeError(f"{path.name}: {key} did not load")
        if "lora_B" in key and not value.abs().sum():
            raise RuntimeError(f"{path.name}: {key} is all zeros (untrained adapter)")
    return state


def code_drift(run: dict[str, Any], repo: Path) -> str:
    """Files under mermaidseg/ and configs/ changed since the run's commit ('' if
    none)."""
    sha = run.get("provenance", {}).get("git_sha")
    if not sha:
        return "unknown (run predates provenance)"
    out = subprocess.run(
        ["git", "diff", "--stat", sha, "HEAD", "--", "mermaidseg/", "configs/"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else f"unknown ({out.stderr.strip()[:80]})"


# --------------------------------------------------------------------------- inference


@torch.inference_mode()
def predict(
    meta_model: runner.MetaModel, ds: Any, indices: list[int], batch_size: int
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Predicted 512x512 class maps and flattened pixel confusion matrices, by dataset
    index.

    Loads items by index (not through ``collate_fn``, which silently drops failed loads
    and would shift predictions onto the wrong photos). Uses the run's autocast setting.
    """
    meta_model.model.eval()
    num_classes = meta_model.num_classes
    maps: dict[int, np.ndarray] = {}
    cms: dict[int, np.ndarray] = {}
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        items = [ds[i] for i in chunk]
        failed = [i for i, (img, _) in zip(chunk, items, strict=True) if img is None]
        if failed:
            raise RuntimeError(f"failed to load val items {failed}")
        images = torch.stack([torch.as_tensor(img) for img, _ in items])
        masks = torch.stack([torch.as_tensor(msk) for _, msk in items]).long()
        targets = meta_model._to_target_labels(masks.to(meta_model.device))
        logits, _ = meta_model.batch_predict(images)
        preds = logits.argmax(dim=1)
        for k, i in enumerate(chunk):
            valid = targets[k] != 0
            cms[i] = torch.bincount(
                (targets[k][valid] * num_classes + preds[k][valid]).cpu(),
                minlength=num_classes**2,
            ).numpy()
            maps[i] = preds[k].to(torch.uint8).cpu().numpy()
    return maps, cms


def reproduction_indices(run: dict[str, Any], n_val: int) -> list[int]:
    """Val indices the run's stored final_eval covered: all, or the old seeded
    sample."""
    if "scope" in run["final_eval"]:
        return list(range(n_val))
    a = run["args"]
    n = a["val_iters"] * a["batch_size"]
    if n >= n_val:
        return list(range(n_val // a["batch_size"] * a["batch_size"]))
    rng = np.random.default_rng(a["seed"])
    return np.sort(rng.choice(n_val, n, replace=False)).tolist()  # drop_last trims nothing


def check_reproduction(
    run: dict[str, Any], cm: np.ndarray, tolerance: float = 0.003
) -> dict[str, float]:
    """Compare a re-scored confusion matrix with the run's stored one.

    MPS kernels are not bit-exact across batch layouts, so agreement is judged on pixel
    accuracy and mean IoU (within ``tolerance``) and the largest cell change is
    reported.
    """
    stored = np.asarray(run["final_eval"]["autocast"]["confusion_matrix"])

    def summary(m: np.ndarray) -> tuple[float, float]:
        tp, support, pred = np.diag(m), m.sum(1), m.sum(0)
        union = support + pred - tp
        present = (support > 0)[1:]
        iou = np.divide(tp, union, out=np.zeros(len(tp)), where=union > 0)[1:]
        return tp.sum() / support.sum(), iou[present].mean()

    (acc_s, miou_s), (acc_r, miou_r) = summary(stored), summary(cm)
    report = {
        "stored_pixel_accuracy": round(float(acc_s), 4),
        "rebuilt_pixel_accuracy": round(float(acc_r), 4),
        "stored_miou_present": round(float(miou_s), 4),
        "rebuilt_miou_present": round(float(miou_r), 4),
        "max_cell_change_share": round(float(np.abs(cm - stored).max() / max(stored.sum(), 1)), 6),
    }
    if abs(acc_s - acc_r) > tolerance or abs(miou_s - miou_r) > tolerance:
        raise RuntimeError(f"{run['_stamp']}: rebuilt model doesn't reproduce its run: {report}")
    return report


# --------------------------------------------------------------------------- points & fields


def image_points(ds: Any, idx: int, source_to_target: np.ndarray) -> tuple[np.ndarray, ...]:
    """Rows, cols (in the stored file's pixel frame) and target class ids of an image's
    points."""
    start, end = int(ds._ann_offsets[idx]), int(ds._ann_offsets[idx + 1])
    labels = ds._ann_label_id[start:end]
    return (
        ds._ann_row[start:end],
        ds._ann_col[start:end],
        source_to_target[labels + ds.global_offset],
    )


def to_grid(rows: np.ndarray, cols: np.ndarray, height: int, width: int, size: int = 512):
    """Point coordinates in a ``size``x``size`` grid the photo was squashed to (per
    axis)."""
    r = np.clip(((rows + 0.5) * size / height).astype(int), 0, size - 1)
    c = np.clip(((cols + 0.5) * size / width).astype(int), 0, size - 1)
    return r, c


def wilson_lower_bound(correct: int, n: int, z: float = 1.96) -> float:
    """95% Wilson lower bound of a proportion, so photos with few points don't top
    sorts."""
    if n == 0:
        return 0.0
    p = correct / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def joined(names: set[str] | list[str]) -> str:
    """Delimited, sorted class names (``|a|b|``) so Data Manager 'contains |b|' filters
    work."""
    return "|" + "|".join(sorted(names)) + "|" if names else "|"


def correctness(gt: np.ndarray, pred: np.ndarray, partial: np.ndarray) -> np.ndarray:
    """'exact' / 'partial' (right family or category) / 'wrong' per point; '' if
    unmapped."""
    level = np.where(pred == gt, "exact", np.where(partial[gt, pred], "partial", "wrong"))
    return np.where(gt == 0, "", level)


def image_fields(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    names: dict[int, str],
    paths: dict[int, list[str]],
    family: np.ndarray,
    category: np.ndarray,
    rare: set[int],
    very_rare: set[int],
) -> dict[str, Any]:
    """Per-photo filter/sort fields from labelled points (mapped points only)."""
    mapped = gt > 0
    g = gt[mapped]
    present = set(g.tolist())
    hard_coral = np.array([paths[t][0] == "hard coral" for t in g], dtype=bool)
    fields: dict[str, Any] = {
        "n_points": int(len(gt)),
        "n_points_scored": int(mapped.sum()),
        "n_unmapped": int((~mapped).sum()),
        "classes": joined({names[t] for t in present}),
        "rare_classes": joined({names[t] for t in present & rare}),
        "very_rare_classes": joined({names[t] for t in present & very_rare}),
        "n_hc_points": int(hard_coral.sum()),
        "n_coral_classes": int(len({t for t in present if paths[t][0] == "hard coral"})),
        "rare_points": int(np.isin(g, list(rare | very_rare)).sum()),
    }
    right = {}
    for run, pred in preds.items():
        p = pred[mapped]
        ok = p == g
        right[run] = ok
        n = len(g)
        fields[f"acc_{run}"] = round(float(ok.mean()), 4) if n else 0.0
        fields[f"acc_lb_{run}"] = round(wilson_lower_bound(int(ok.sum()), n), 4)
        fields[f"wrong_{run}"] = int((~ok).sum())
        fields[f"acc_hc_{run}"] = (
            round(float(ok[hard_coral].mean()), 4) if hard_coral.any() else 0.0
        )
        fields[f"acc_family_{run}"] = round(float(family[g, p].mean()), 4) if n else 0.0
        fields[f"acc_cat_{run}"] = round(float(category[g, p].mean()), 4) if n else 0.0
        fields[f"rare_hits_{run}"] = int((ok & np.isin(g, list(rare | very_rare))).sum())
        mistakes = Counter((int(a), int(b)) for a, b in zip(g[~ok], p[~ok], strict=True))
        top = mistakes.most_common(1)
        fields[f"top_confusion_{run}"] = (
            f"{names[top[0][0][0]]} → {names[top[0][0][1]]} ({top[0][1]})" if top else ""
        )
    labels = list(preds)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            fields[f"{a}_right_{b}_wrong"] = int((right[a] & ~right[b]).sum())
            fields[f"{b}_right_{a}_wrong"] = int((right[b] & ~right[a]).sum())
    stacked = np.stack([pred[mapped] for pred in preds.values()])
    fields["n_models_disagree"] = int((stacked != stacked[0]).any(axis=0).sum())
    return fields


# --------------------------------------------------------------------------- rendering


def hex_color(rgb: np.ndarray | tuple) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(c) for c in rgb))


def draw_dots(
    image: Image.Image, xs: np.ndarray, ys: np.ndarray, fills: list[tuple | None], radius: int = 6
) -> Image.Image:
    """Dots with a dark outline; ``None`` fill draws a hollow white ring (unmapped
    point)."""
    draw = ImageDraw.Draw(image)
    for x, y, fill in zip(xs, ys, fills, strict=True):
        box = [x - radius, y - radius, x + radius, y + radius]
        if fill is None:
            draw.ellipse(box, outline=(255, 255, 255), width=2)
        else:
            draw.ellipse(box, fill=tuple(int(c) for c in fill), outline=(20, 20, 20), width=2)
    return image


def legend_strip(
    rows: list[tuple[str, np.ndarray, str]], width: int, row_height: int = 22
) -> Image.Image:
    """Swatch + class name + note per row (only this photo's classes)."""
    strip = Image.new("RGB", (width, row_height * max(len(rows), 1) + 8), (250, 250, 250))
    draw, font = ImageDraw.Draw(strip), ImageFont.load_default()
    for k, (name, color, note) in enumerate(rows):
        y = 4 + k * row_height
        draw.rectangle([6, y + 3, 22, y + row_height - 5], fill=tuple(int(c) for c in color))
        draw.text((30, y + 4), f"{name}   {note}", fill=(20, 20, 20), font=font)
    return strip


def stack(images: list[Image.Image], horizontal: bool, gap: int = 6) -> Image.Image:
    if horizontal:
        size = (
            sum(i.width for i in images) + gap * (len(images) - 1),
            max(i.height for i in images),
        )
    else:
        size = (
            max(i.width for i in images),
            sum(i.height for i in images) + gap * (len(images) - 1),
        )
    out, offset = Image.new("RGB", size, (255, 255, 255)), 0
    for img in images:
        out.paste(img, (offset, 0) if horizontal else (0, offset))
        offset += (img.width if horizontal else img.height) + gap
    return out


def save_jpeg(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=JPEG_QUALITY)


# --------------------------------------------------------------------------- Label Studio


def label_config(run_labels: list[str], class_colors: dict[str, str]) -> str:
    """Read-only browsing view: labelled points, per-model panels, composite, triage."""
    panels = [
        '    <View style="width:49%"><Header value="labelled points (hover for class)"/>'
        '<Image name="gt" value="$gt" zoom="true" zoomControl="true"/></View>'
    ]
    for run in run_labels:
        for view in ("class", "category"):
            panels.append(
                f'    <View style="width:49%"><Header value="{run}: {view} view"/>'
                f'<Image name="{run}_{view}" value="${run}_{view}" zoom="true" zoomControl="true"/>'
                "</View>"
            )
    labels = "\n".join(
        f'      <Label value="{name}" background="{color}"/>'
        for name, color in class_colors.items()
    )
    return f"""<View>
  <Header value="$image_id (source $source_id)"/>
  <View style="display:flex; flex-wrap:wrap; gap:8px">
{chr(10).join(panels)}
  </View>
  <KeyPointLabels name="gt_points" toName="gt" smart="false">
{labels}
  </KeyPointLabels>
  <Header value="all panels together (zoom moves every panel)"/>
  <Image name="composite" value="$composite" zoom="true" zoomControl="true"/>
  <Header value="Triage"/>
  <Choices name="triage" toName="gt" choice="multiple" showInline="true">
    <Choice value="label error"/>
    <Choice value="model error"/>
    <Choice value="ambiguous"/>
    <Choice value="poor image (blur / turbidity / shadow)"/>
  </Choices>
  <TextArea name="notes" toName="gt" placeholder="notes" maxSubmissions="1" editable="true"/>
</View>
"""


def keypoint_prediction(
    rows: np.ndarray,
    cols: np.ndarray,
    gt: np.ndarray,
    names: dict[int, str],
    height: int,
    width: int,
) -> dict[str, Any]:
    """Labelled points as a Label Studio pre-annotation (percent coordinates) on the gt
    panel."""
    results = [
        {
            "from_name": "gt_points",
            "to_name": "gt",
            "type": "keypointlabels",
            "value": {
                "x": round((c + 0.5) / width * 100, 3),
                "y": round((r + 0.5) / height * 100, 3),
                "width": 0.6,
                "keypointlabels": [names[int(t)]],
            },
        }
        for r, c, t in zip(rows, cols, gt, strict=True)
        if t > 0
    ]
    return {"model_version": "labelled points", "result": results}


README = """# Browsing predictions: {set_name}

Runs: {runs}

## Launch
1. `make label-studio` (from the repo root), then open http://127.0.0.1:8080 and sign up locally.
2. `make label-studio-setup SET={set_name}` with `LABEL_STUDIO_API_KEY` set (account -> Access token),
   or by hand: create a project, paste `label_config.xml` (Settings -> Labeling Interface), add a
   Local Storage at `{abs_dir}` (Settings -> Cloud Storage -> Local files; do NOT sync), then
   import `tasks.json`.

## Useful Data Manager filters and sorts
- Rare corals: `rare_classes` contains `|siderastrea siderea|` (names are lower-case, `|`-delimited).
- Worst photos for a model: sort `acc_lb_<run>` ascending (Wilson lower bound; 5-point photos don't dominate).
- Hard coral only: sort `acc_hc_<run>`; filter `n_hc_points` > 0.
- Where models differ: sort `n_models_disagree`, or `<a>_right_<b>_wrong` descending.
- A specific confusion: `top_confusion_<run>` contains `→ sand`.

## Reading the panels
- Dots on model panels: green = exact class, amber = right family or category, red = wrong,
  hollow white = labelled point with no target class (unmapped).
- Category view colours the 11 root categories; class view colours hard corals by family.

## Caveats
- `acc_*` is accuracy at labelled points; it differs from the runs' pixel-weighted `final_eval`.
- Image-holdout photos share reefs and cameras with training, so they look optimistic.
- 5-epoch local runs; blocky edges come from the 32x32 patch grid (16 px at 512).
"""


# --------------------------------------------------------------------------- main


def main_checkout() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(out.stdout.strip()).parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--set", required=True, help="output set name ([a-z0-9_-])")
    ap.add_argument(
        "--run", action="append", required=True, help="label=stamp, e.g. lora=20261017_221726"
    )
    ap.add_argument(
        "--runs-dir", type=Path, default=None, help="default: <main checkout>/data/local_runs"
    )
    ap.add_argument(
        "--max-images", type=int, default=None, help="render a seeded sample (all are scored)"
    )
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overwrite", action="store_true", help="re-render panels that already exist")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "botocore", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not SET_NAME.match(args.set):
        raise SystemExit("--set must match [a-z0-9_-]+")
    repo = Path(__file__).resolve().parents[2]
    runs_dir = args.runs_dir or main_checkout() / "data" / "local_runs"
    runs: dict[str, dict[str, Any]] = {}
    for spec in args.run:
        label, _, stamp = spec.partition("=")
        if not RUN_LABEL.match(label) or not stamp:
            raise SystemExit(f"--run {spec!r}: use label=stamp with a lower-case label")
        runs[label] = load_run(stamp, runs_dir)
    check_comparable(runs)
    device = runner._device(args.device)

    maps: dict[str, dict[int, np.ndarray]] = {}
    manifest_runs: dict[str, Any] = {}
    setup = None
    for label, run in runs.items():
        torch.manual_seed(0)
        setup = runner.prepare_run(run_args(run), device)
        assert_registry_matches(setup, run)
        load_trainable_weights(setup.meta_model.model, run["_weights"])
        val = setup.dataset_dict[("coralnet", "val")]
        maps[label], cms = predict(setup.meta_model, val, list(range(len(val))), args.batch_size)
        repro = reproduction_indices(run, len(val))
        cm = np.sum([cms[i] for i in repro], axis=0).reshape(setup.meta_model.num_classes, -1)
        report = check_reproduction(run, cm)
        if val.num_load_failures():
            raise RuntimeError(f"{label}: {val.num_load_failures()} val images failed to load")
        drift = code_drift(run, repo)
        logging.info(
            "%s (%s): reproduced %s | code drift: %s", label, run["_stamp"], report, drift or "none"
        )
        manifest_runs[label] = {
            "stamp": run["_stamp"],
            "weights": str(run["_weights"]),
            "provenance": run.get("provenance"),
            "reproduction": {**report, "images": len(repro)},
            "code_drift_since_run": drift,
        }
        setup.meta_model = None  # free the model; keep data + registry for rendering
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    assert setup is not None
    val = setup.dataset_dict[("coralnet", "val")]
    registry, s2t = setup.registry, setup.source_to_target
    num_classes = registry.num_target_classes
    names = {0: "background", **registry.target_id2label}
    paths = runner.class_root_paths(names, registry.benthic_hierarchy)
    cls_pal, cat_pal = class_palette(paths, num_classes), category_palette(paths, num_classes)
    family = runner.credit_matrix(paths, num_classes, 1)
    category = runner.credit_matrix(paths, num_classes, 0)
    scored = runner.scored_points_per_class(val, list(range(len(val))), s2t, num_classes)
    rare = {i for i in range(1, num_classes) if 20 <= scored[i] < 100}
    very_rare = {i for i in range(1, num_classes) if 0 < scored[i] < 20}

    out_dir = (
        run_args(next(iter(runs.values()))).root[0].resolve().parent
        / "label_studio_viewer"
        / args.set
    )
    render = list(range(len(val)))
    if args.max_images and args.max_images < len(val):
        render = np.sort(
            np.random.default_rng(0).choice(len(val), args.max_images, replace=False)
        ).tolist()

    point_rows, image_rows, tasks = [], [], []
    labels = list(runs)
    for n, idx in enumerate(render, 1):
        meta = val.df_images.iloc[idx].to_dict()
        source, image_id = int(meta["source_id"]), str(meta["image_id"])
        rel = f"s{source}/{image_id}"
        photo = val.read_image(**meta)
        height, width = photo.shape[:2]
        rows, cols, gt = image_points(val, idx, s2t)
        gr, gc_ = to_grid(rows, cols, height, width)
        preds = {run: maps[run][idx][gr, gc_].astype(np.int64) for run in labels}
        fields = image_fields(gt, preds, names, paths, family, category, rare, very_rare)
        levels = {run: correctness(gt, preds[run], family | category) for run in labels}
        for k in range(len(gt)):
            point_rows.append(
                {
                    "image_id": image_id,
                    "source_id": source,
                    "row": int(rows[k]),
                    "col": int(cols[k]),
                    "gt": names[int(gt[k])] if gt[k] else "",
                    **{f"pred_{run}": names[int(preds[run][k])] for run in labels},
                    **{f"level_{run}": str(levels[run][k]) for run in labels},
                }
            )
        image_rows.append({"image_id": image_id, "source_id": source, **fields})

        scale = min(1.0, DISPLAY_LONG_SIDE / max(height, width))
        dw, dh = round(width * scale), round(height * scale)
        xs, ys = (cols + 0.5) * dw / width, (rows + 0.5) * dh / height
        composite_path = out_dir / "panels" / "composite" / f"{rel}.jpg"
        if args.overwrite or not composite_path.exists():
            disp = np.asarray(Image.fromarray(photo).resize((dw, dh), Image.BILINEAR))
            gt_panel = draw_dots(
                Image.fromarray(disp), xs, ys, [cls_pal[t] if t else None for t in gt]
            )
            save_jpeg(gt_panel, out_dir / "panels" / "gt" / f"{rel}.jpg")
            class_panels, areas = [], {}
            for run in labels:
                pred_disp = np.asarray(
                    Image.fromarray(maps[run][idx]).resize((dw, dh), Image.NEAREST)
                )
                areas[run] = np.bincount(pred_disp.ravel(), minlength=num_classes) / pred_disp.size
                fills = [None if not lvl else CORRECTNESS_COLORS[lvl] for lvl in levels[run]]
                for view, pal in (("class", cls_pal), ("category", cat_pal)):
                    panel = Image.fromarray(blend(disp, pal[pred_disp], OVERLAY_ALPHA))
                    draw_dots(panel, xs, ys, fills)
                    save_jpeg(panel, out_dir / "panels" / view / run / f"{rel}.jpg")
                    if view == "class":
                        class_panels.append(panel)
                map_img = Image.fromarray(maps[run][idx], mode="P")
                map_img.putpalette(cls_pal.flatten().tolist())
                map_path = out_dir / "maps" / run / f"{rel}.png"
                map_path.parent.mkdir(parents=True, exist_ok=True)
                map_img.save(map_path)
            shown = sorted(
                {int(t) for t in gt if t}
                | {c for run in labels for c in np.flatnonzero(areas[run] >= 0.01) if c}
            )
            gt_counts = Counter(int(t) for t in gt if t)
            legend = legend_strip(
                [
                    (
                        names[c],
                        cls_pal[c],
                        f"pts {gt_counts.get(c, 0)}  "
                        + "  ".join(f"{run} {areas[run][c]:.0%}" for run in labels),
                    )
                    for c in shown
                ],
                width=dw * (1 + len(labels)),
            )
            save_jpeg(
                stack([stack([gt_panel, *class_panels], True), legend], False), composite_path
            )

        url = f"/data/local-files/?d=label_studio_viewer/{args.set}"
        data = {
            "image_id": image_id,
            "source_id": source,
            "gt": f"{url}/panels/gt/{rel}.jpg",
            "composite": f"{url}/panels/composite/{rel}.jpg",
            **{
                f"{run}_{view}": f"{url}/panels/{view}/{run}/{rel}.jpg"
                for run in labels
                for view in ("class", "category")
            },
            **fields,
        }
        tasks.append(
            {
                "data": data,
                "predictions": [keypoint_prediction(rows, cols, gt, names, height, width)],
            }
        )
        if n % 100 == 0:
            logging.info("rendered %d / %d photos", n, len(render))

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(point_rows).to_parquet(out_dir / "points.parquet", index=False)
    pd.DataFrame(image_rows).to_parquet(out_dir / "per_image.parquet", index=False)
    (out_dir / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, allow_nan=False))
    present = sorted({int(t) for idx in render for t in image_points(val, idx, s2t)[2] if t})
    (out_dir / "label_config.xml").write_text(
        label_config(labels, {names[c]: hex_color(cls_pal[c]) for c in present})
    )
    (out_dir / "palette.json").write_text(
        json.dumps(
            {
                names[c]: {"class": hex_color(cls_pal[c]), "category": hex_color(cat_pal[c])}
                for c in range(1, num_classes)
            },
            indent=1,
        )
    )
    (out_dir / "README.md").write_text(
        README.format(
            set_name=args.set,
            runs=", ".join(f"{k}={v['_stamp']}" for k, v in runs.items()),
            abs_dir=out_dir,
        )
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "set": args.set,
                "runs": manifest_runs,
                "rendered_images": len(render),
                "val_images": len(val),
                "rare_classes": sorted(names[c] for c in rare),
                "very_rare_classes": sorted(names[c] for c in very_rare),
                "renderer_provenance": runner.git_provenance(Path(__file__).resolve().parent),
            },
            indent=2,
        )
    )
    logging.info("Wrote %d tasks to %s", len(tasks), out_dir)


if __name__ == "__main__":
    main()
