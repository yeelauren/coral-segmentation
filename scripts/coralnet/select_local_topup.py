"""Select CoralNet images to add to the local subset and write an ordered target list.

Reads only local files (no S3, no CoralNet): the annotation-level training manifest, the
manifest of the images already on disk, a source table with regions and visibility, the label
coverage report and the benthic hierarchy cache. The MERMAID label mappings are read from
``--label-mappings`` when given, otherwise fetched from the public MERMAID API.

Usage:
    uv run --extra coralnet python scripts/coralnet/select_local_topup.py \
        --manifest <data>/backups/.../coralnet_training_manifest_20260623_nogit.parquet \
        --local-manifest <data>/coralnet_local_subset/subset_manifest.parquet \
        --sources <data>/coralnet_local_topup/inputs/coralnet_sources_geo.parquet \
        --hierarchy <data>/coralnet_local_subset/benthic_hierarchy.json \
        --out <data>/coralnet_local_topup/targets.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import ibis
import pandas as pd
import yaml

from mermaidseg.datasets.coralnet.preprocessing.local_topup import (
    TopUpConfig,
    build_label_table,
    load_label_mappings,
    parse_unmapped_label_names,
    select_targets,
    summarise_candidates,
)

logger = logging.getLogger("select_local_topup")


def load_whitelist(data_config: Path) -> list[int]:
    """Train and validation CoralNet source whitelists from a data config."""
    coralnet = yaml.safe_load(data_config.read_text())["data"]["coralnet"]
    sources: set[int] = set()
    for split in ("train", "val"):
        sources.update(int(s) for s in (coralnet.get(split) or {}).get("whitelist_sources") or [])
    return sorted(sources)


def summarise(targets: pd.DataFrame) -> str:
    by_tier = targets.groupby("tier", sort=False).agg(
        images=("image_id", "size"),
        sources=("source_id", "nunique"),
        est_gb=("est_bytes", lambda b: round(b.sum() / 1e9, 2)),
    )
    by_region = (
        targets.assign(region=targets["region"].fillna("(no region)"))
        .groupby("region")
        .agg(images=("image_id", "size"), est_gb=("est_bytes", lambda b: round(b.sum() / 1e9, 2)))
        .sort_values("images", ascending=False)
    )
    total = f"{len(targets):,} images, {targets['est_bytes'].sum() / 1e9:.1f} GB estimated"
    return f"{by_tier.to_string()}\n\n{by_region.to_string()}\n\nTotal: {total}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--hierarchy", type=Path, required=True, help="{child: parent} JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--coverage", type=Path, default=Path("reports/coralnet_label_coverage.parquet")
    )
    parser.add_argument(
        "--unmapped-names", type=Path, default=Path("reports/coralnet_unmapped_labels.md")
    )
    parser.add_argument("--label-mappings", type=Path, default=None, help="CSV snapshot")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_config.yaml"))
    parser.add_argument("--budget-gb", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = TopUpConfig(seed=args.seed)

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
    sources = pd.read_parquet(args.sources)
    private_sources = sources.loc[sources["visibility"] == "private", "source_id"].tolist()
    logger.info(
        "Labels: %d (%d bleached, %d hard coral). Sources: %d (%d private, skipped)",
        len(labels),
        int(labels["is_bleached"].sum()),
        int(labels["is_hard_coral"].sum()),
        len(sources),
        len(private_sources),
    )

    candidates = summarise_candidates(
        ibis.read_parquet(args.manifest, table_name="manifest"),
        labels,
        ibis.read_parquet(args.local_manifest, table_name="local_manifest"),
        private_sources,
        config,
    )
    logger.info("Candidate images: %s", f"{len(candidates.images):,}")

    targets = select_targets(
        candidates,
        sources,
        load_whitelist(args.data_config),
        config,
        budget_bytes=int(args.budget_gb * 1e9),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    targets.to_parquet(args.out, index=False)
    logger.info("Wrote %s", args.out)
    print(summarise(targets))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
