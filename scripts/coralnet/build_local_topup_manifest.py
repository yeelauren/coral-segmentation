"""Write the annotation manifest for the images saved by ``download_local_topup.py``.

Reads only local files: the training manifest, the top-up folder's ``targets.parquet`` and
``download_log.parquet``, the label coverage report and the benthic hierarchy cache. The MERMAID
label mappings are read from ``--label-mappings`` when given, otherwise fetched from the public
MERMAID API. Every image the log records as saved must be on disk, or nothing is written.

Usage:
    uv run --extra coralnet python scripts/coralnet/build_local_topup_manifest.py \
        --manifest <data>/backups/.../coralnet_training_manifest_20260623_nogit.parquet \
        --root <data>/coralnet_local_topup \
        --hierarchy <data>/coralnet_local_subset/benthic_hierarchy.json \
        --label-mappings <data>/coralnet_local_topup/inputs/mermaid_labelmappings_coralnet_<date>.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import ibis
import pandas as pd

from mermaidseg.datasets.coralnet.preprocessing.local_manifest import build_subset_manifest
from mermaidseg.datasets.coralnet.preprocessing.local_topup import (
    IMAGE_KEYS,
    TopUpConfig,
    build_label_table,
    load_label_mappings,
    parse_unmapped_label_names,
    rare_mermaid_labels,
)

logger = logging.getLogger("build_local_topup_manifest")

SAVED_STATUSES = ["ok", "exists"]


def load_saved_images(targets: pd.DataFrame, log: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Images the log records as saved, with their tier and region, checked against the disk."""
    saved = log.loc[log["status"].isin(SAVED_STATUSES), IMAGE_KEYS].merge(
        targets[[*IMAGE_KEYS, "tier", "region"]], on=IMAGE_KEYS, how="left", validate="one_to_one"
    )
    if saved["tier"].isna().any():
        raise SystemExit("The download log has saved images that are not in the target list.")
    missing = [
        path
        for source_id, image_id in zip(saved["source_id"], saved["image_id"], strict=True)
        if not (path := root / "images" / f"s{source_id}" / f"{image_id}.jpg").is_file()
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} images the log records as saved are not on disk, e.g. {missing[0]}. "
            "Rerun download_local_topup.py to fetch them again."
        )
    return saved


def summarise(manifest: pd.DataFrame) -> str:
    by_tier = manifest.groupby("tier").agg(
        images=("image_id", "nunique"),
        points=("image_id", "size"),
        hard_coral=("is_hard_coral", "sum"),
        bleached=("is_bleached", "sum"),
        rare_label=("is_rare_label", "sum"),
    )
    total = (
        f"{len(manifest):,} points on {manifest['image_id'].nunique():,} images "
        f"from {manifest['source_id'].nunique():,} sources"
    )
    return f"{by_tier.to_string()}\n\nTotal: {total}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Folder that holds images/")
    parser.add_argument("--hierarchy", type=Path, required=True, help="{child: parent} JSON")
    parser.add_argument(
        "--targets", type=Path, default=None, help="Default: <root>/targets.parquet"
    )
    parser.add_argument(
        "--log", type=Path, default=None, help="Default: <root>/download_log.parquet"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Default: <root>/subset_manifest.parquet"
    )
    parser.add_argument(
        "--labels-out", type=Path, default=None, help="Also write the label table here"
    )
    parser.add_argument(
        "--coverage", type=Path, default=Path("reports/coralnet_label_coverage.parquet")
    )
    parser.add_argument(
        "--unmapped-names", type=Path, default=Path("reports/coralnet_unmapped_labels.md")
    )
    parser.add_argument("--label-mappings", type=Path, default=None, help="CSV snapshot")
    parser.add_argument(
        "--rare-label-max-annotations",
        type=int,
        default=TopUpConfig().rare_label_max_annotations,
        help="A MERMAID label with fewer annotations than this in the whole manifest is rare",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    out = args.out or args.root / "subset_manifest.parquet"

    saved = load_saved_images(
        pd.read_parquet(args.targets or args.root / "targets.parquet"),
        pd.read_parquet(args.log or args.root / "download_log.parquet"),
        args.root,
    )
    logger.info("Saved images on disk: %s", f"{len(saved):,}")

    try:
        mappings = load_label_mappings(args.label_mappings)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    labels = build_label_table(
        pd.read_parquet(args.coverage),
        mappings,
        json.loads(args.hierarchy.read_text()),
        parse_unmapped_label_names(args.unmapped_names.read_text()),
    )
    training_manifest = ibis.read_parquet(args.manifest, table_name="manifest")
    rare_labels = rare_mermaid_labels(training_manifest, labels, args.rare_label_max_annotations)
    logger.info("Labels: %d (%d MERMAID labels are rare)", len(labels), len(rare_labels))

    manifest = build_subset_manifest(training_manifest, saved, labels, rare_labels)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out, index=False)
    logger.info("Wrote %s", out)
    if args.labels_out is not None:
        labels.assign(is_rare_label=labels["mermaid_label"].isin(rare_labels)).to_parquet(
            args.labels_out, index=False
        )
        logger.info("Wrote %s", args.labels_out)
    print(summarise(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
