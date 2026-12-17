"""Compare the legacy and Lightning training engines from local-run results JSONs.

Reads the ``local-coralnet-*.json`` files written by ``local_train_coralnet.py`` and, for each
(group, config) pair, checks whether the Lightning runs' mean of each final metric falls inside
the band spanned by the legacy runs. Runs are selected by ``--tag KEY``: a run matches when its
``args.tag`` list holds an entry ``KEY=<value>``, and ``<value>`` becomes the group label.
A run with no ``engine`` arg predates ``--engine`` and counts as ``legacy``.

Usage:
    uv run python scripts/diagnostics/parity_report.py --runs-dir data/local_runs --tag parity
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = (
    "final_miou",
    "final_accuracy",
    "final_miou_weighted",
    "late_train_loss",
    "final_tree_distance",
)
LATE_EPOCHS = 2


def band_verdict(legacy: Sequence[float], candidate: Sequence[float], widen: float = 0.5) -> bool:
    """Whether the candidate engine's mean sits inside the legacy runs' band.

    Spec's rule: compare ``mean(candidate)`` against the legacy ``[min, max]`` range, widened by
    ``widen * (max - min)`` on each side.

    Lauren decides: whether the band edges are inclusive or strict, and what a zero-width band
    (all legacy values equal) means.
    """
    raise NotImplementedError(
        "TODO(Lauren): implement band_verdict (edge inclusivity and the zero-width band are "
        "yours to decide; see the docstring)"
    )


def _tag_value(tags: Sequence[str], key: str) -> str | None:
    prefix = f"{key}="
    for entry in tags:
        if entry.startswith(prefix):
            return entry[len(prefix) :]
    return None


def _config_label(args: dict, trained_epochs: int | None = None) -> str:
    """The config files plus the run shape, so runs of different lengths aren't pooled.

    A run written before one of these args existed shows ``None`` for it.
    """
    configs = f"{Path(args['config_training']).stem} + {Path(args['config_model']).stem}"
    shape = (
        f"epochs={args.get('epochs')} iters={args.get('iters_per_epoch')} "
        f"batch={args.get('batch_size')}"
    )
    # A run that stopped early is not comparable with one that trained every epoch.
    if trained_epochs is not None and trained_epochs != args.get("epochs"):
        shape += f" trained={trained_epochs}"
    return f"{configs} {shape}"


def _run_row(payload: dict, group: str) -> dict | None:
    args = payload["args"]
    results = payload.get("results") or {}
    if not results:
        return None
    epochs = sorted(results, key=int)
    final = results[epochs[-1]]["validation_metrics"]
    late = [results[e]["loss"]["train/loss"] for e in epochs[-LATE_EPOCHS:]]
    train_seed = args.get("train_seed")
    return {
        "engine": args.get("engine") or "legacy",
        "group": group,
        "config": _config_label(args, len(epochs)),
        "seed": args["seed"] if train_seed is None else train_seed,
        "final_miou": final.get("miou", math.nan),
        "final_accuracy": final.get("accuracy", math.nan),
        "final_miou_weighted": final.get("miou_weighted", math.nan),
        "late_train_loss": float(np.mean(late)),
        "final_tree_distance": final.get("mean_tree_distance", math.nan),
    }


def load_runs(runs_dir: Path, tag: str) -> pd.DataFrame:
    """One row per results JSON in ``runs_dir`` whose ``args.tag`` has an entry ``tag=<value>``.

    Columns: ``engine`` (missing means legacy), ``group`` (the tag value), ``config`` (the
    training and model config stems plus ``epochs``, ``iters_per_epoch`` and
    ``batch_size``), ``seed`` (``train_seed``, else ``seed``), ``final_miou``,
    ``final_accuracy``, ``final_miou_weighted``, ``late_train_loss`` (mean ``train/loss`` of the last
    2 epochs) and ``final_tree_distance`` (``mean_tree_distance``; NaN when not logged).
    Metrics are the final epoch's validation metrics.
    """
    rows = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        payload = json.loads(path.read_text())
        args = payload.get("args") if isinstance(payload, dict) else None
        if not args:
            continue
        group = _tag_value(args.get("tag") or [], tag)
        if group is None:
            continue
        row = _run_row(payload, group)
        if row is not None:
            rows.append(row)
    columns = ["engine", "group", "config", "seed", *METRICS]
    return pd.DataFrame(rows, columns=columns)


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (group, config, metric): legacy min/max/mean, Lightning mean and run counts."""
    rows = []
    for (group, config), sub in df.groupby(["group", "config"], sort=True):
        legacy = sub[sub["engine"] == "legacy"]
        light = sub[sub["engine"] == "lightning"]
        for metric in METRICS:
            leg = legacy[metric].dropna().tolist()
            cand = light[metric].dropna().tolist()
            if not leg and not cand:
                continue
            rows.append(
                {
                    "group": group,
                    "config": config,
                    "metric": metric.removeprefix("final_"),
                    "legacy": leg,
                    "lightning": cand,
                }
            )
    return pd.DataFrame(rows, columns=["group", "config", "metric", "legacy", "lightning"])


def _fmt(value: float | None) -> str:
    return "-" if value is None or math.isnan(value) else f"{value:.4f}"


def _verdict(legacy: list[float], lightning: list[float]) -> str:
    """``pass``/``fail``; raises NotImplementedError while ``band_verdict`` is a stub."""
    if not legacy or not lightning:
        return "fail (missing engine)"
    return "pass" if band_verdict(legacy, lightning) else "fail"


def render(table: pd.DataFrame, verdicts: list[str]) -> str:
    lines = [
        f"{'group':<9} {'config':<84} {'metric':<15} {'n(leg/lit)':<10} "
        f"{'leg min':>8} {'leg max':>8} {'leg mean':>8} {'lit mean':>8}  verdict"
    ]
    for (_, r), verdict in zip(table.iterrows(), verdicts, strict=True):
        leg, cand = r["legacy"], r["lightning"]
        lines.append(
            f"{r['group']:<9} {r['config']:<84} {r['metric']:<15} "
            f"{f'{len(leg)}/{len(cand)}':<10} "
            f"{_fmt(min(leg) if leg else None):>8} {_fmt(max(leg) if leg else None):>8} "
            f"{_fmt(float(np.mean(leg)) if leg else None):>8} "
            f"{_fmt(float(np.mean(cand)) if cand else None):>8}  {verdict}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="tag key; runs with KEY=<value> match")
    args = parser.parse_args(argv)

    df = load_runs(args.runs_dir, args.tag)
    if df.empty:
        raise SystemExit(f"No runs in {args.runs_dir} with a '{args.tag}=...' tag.")
    table = build_table(df)

    try:
        verdicts = [_verdict(r["legacy"], r["lightning"]) for _, r in table.iterrows()]
    except NotImplementedError as exc:
        print(render(table, ["TODO"] * len(table)))
        print(f"\nband_verdict is not implemented yet: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    print(render(table, verdicts))
    if any(v != "pass" for v in verdicts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
