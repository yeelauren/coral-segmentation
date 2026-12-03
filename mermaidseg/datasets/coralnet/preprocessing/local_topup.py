"""Choose which CoralNet images to add to a local subset.

Everything here works from the annotation-level training manifest, so no image is opened or
downloaded. The output is an ordered target list: the earlier an image appears, the more it is
worth keeping if a size budget cuts the list short.

Tiers, in priority order:

1. ``rare_labels``: images carrying a MERMAID label that is rare in the whole corpus.
2. ``bleaching``: the images richest in bleaching labels, a few per source.
3. ``growth_forms``: top up each growth form to a target number of local annotations.
4. ``class_top_up``: the same for each trained class.
5. ``geography``: a per-source sample with a cap that depends on the source's region. Regions
   outside ``TopUpConfig.region_caps`` only contribute images that contain hard coral.
6. ``whitelist``: a per-source sample from whitelisted sources that have no local images.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import ibis
import numpy as np
import pandas as pd
from ibis import _

IMAGE_KEYS = ["source_id", "image_id"]

# Measured on the existing local subset: megabytes on disk per megapixel.
MB_PER_MEGAPIXEL_RESIZED = 0.485
MB_PER_MEGAPIXEL_ORIGINAL = 0.348

HARD_CORAL_ROOT = "hard coral"
BLEACHED_LABELS = frozenset({"bleached coral", "bleached soft coral"})

ScoreFn = Callable[[pd.DataFrame], pd.Series]


def _default_region_caps() -> dict[str, int]:
    return {
        "Eastern Indo-Pacific": 50,
        "Western Indo-Pacific": 50,
        "Tropical Atlantic": 50,
        "Central Indo-Pacific": 20,
    }


@dataclass(frozen=True)
class TopUpConfig:
    """Knobs for the selection. Defaults match the agreed plan."""

    rare_label_max_annotations: int = 150
    bleaching_per_source: int = 10
    top_up_target: int = 1000
    top_up_per_source: int = 25
    # Reef regions: images are sampled at random within each source, up to the cap.
    region_caps: Mapping[str, int] = field(default_factory=_default_region_caps)
    # Any other located region: only images containing hard coral, up to this cap per source.
    hard_coral_only_cap: int = 50
    whitelist_per_source: int = 30
    seed: int = 0


@dataclass(frozen=True)
class Candidates:
    """Compact tables describing the images that could be downloaded."""

    images: pd.DataFrame
    class_counts: pd.DataFrame
    growth_form_counts: pd.DataFrame
    local_class_counts: dict[str, int]
    local_growth_form_counts: dict[str, int]
    local_source_ids: set[int]


# --- label table -----------------------------------------------------------------------------


def root_category(label: str | None, hierarchy: Mapping[str, str | None]) -> str | None:
    """Walk ``{child: parent}`` (lowercase names) from ``label`` to its root category."""
    if label is None:
        return None
    node = label.lower()
    seen = {node}
    while True:
        parent = hierarchy.get(node)
        if not parent or parent in seen:
            return node
        seen.add(parent)
        node = parent


def parse_unmapped_label_names(markdown: str) -> dict[str, str]:
    """Read ``{coralnet_id: label name}`` from ``reports/coralnet_unmapped_labels.md``.

    Only table rows whose first cell is a number are read, so the header, the separator and
    the prose around the table are ignored.
    """
    names: dict[str, str] = {}
    for line in markdown.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0].isdigit():
            names[cells[0]] = cells[1]
    return names


def build_label_table(
    coverage: pd.DataFrame,
    mappings: Mapping[str, Mapping[str, object]],
    hierarchy: Mapping[str, str | None],
    unmapped_names: Mapping[str, str],
) -> pd.DataFrame:
    """One row per CoralNet label id with everything the tiers need to know about it.

    Args:
        coverage: ``reports/coralnet_label_coverage.parquet``: ``coralnet_id`` and
            ``final_target`` (the trained class after roll-up, null when the label trains as
            background).
        mappings: CoralNet label mappings keyed by id string, as returned by
            ``fetch_coralnet_label_mappings``.
        hierarchy: Benthic ``{child: parent}`` with lowercase names.
        unmapped_names: CoralNet label names for ids with no MERMAID mapping.

    A label counts as bleached when it maps to a bleaching attribute or its CoralNet name
    contains "bleach", so unmapped bleaching labels are kept. That is deliberately broad: it
    also catches a few non-coral labels ("bleached cca") and it does not catch paling labels
    ("Porites thick pale").
    """
    rows = []
    for coralnet_id, trained in zip(
        coverage["coralnet_id"].astype(str), coverage["final_target"], strict=True
    ):
        mapping = mappings.get(coralnet_id) or {}
        label = mapping.get("benthic_attribute_name") or None
        name = mapping.get("provider_label") or unmapped_names.get(coralnet_id) or ""
        root = root_category(label, hierarchy)
        rows.append(
            {
                "coralnet_id": int(coralnet_id),
                "mermaid_label": label,
                "growth_form": mapping.get("growth_form_name") or None,
                "trained_class": None if pd.isna(trained) else trained,
                "root_category": root,
                "is_hard_coral": root == HARD_CORAL_ROOT,
                "is_bleached": (label or "").lower() in BLEACHED_LABELS
                or "bleach" in str(name).lower(),
            }
        )
    table = pd.DataFrame(rows)
    text_columns = ["mermaid_label", "growth_form", "trained_class", "root_category"]
    table[text_columns] = (
        table[text_columns].astype(object).where(table[text_columns].notna(), None)
    )
    return table


# --- candidate summary (ibis) ----------------------------------------------------------------


def _counts_by_key(annotations: ibis.Table, column: str, keys: Iterable[str]) -> pd.DataFrame:
    """Annotations per image for each of ``keys`` in ``column``: [source_id, image_id, key, n]."""
    wanted = sorted(keys)
    if not wanted:
        return _empty_frame(key="object", n="int64")
    return (
        annotations.filter(_[column].isin(wanted))
        .group_by([*IMAGE_KEYS, _[column].name("key")])
        .agg(n=_.count())
        .order_by([*IMAGE_KEYS, "key"])
    ).to_pandas()


def _local_counts(local_annotations: ibis.Table, column: str) -> dict[str, int]:
    counts = (
        local_annotations.filter(_[column].notnull())  # noqa: PD004 — ibis API, not pandas
        .group_by(_[column].name("key"))
        .agg(n=_.count())
    ).to_pandas()
    return {str(key): int(n) for key, n in zip(counts["key"], counts["n"], strict=True)}


def rare_mermaid_labels(
    manifest: ibis.Table, labels: pd.DataFrame, max_annotations: int
) -> set[str]:
    """MERMAID labels with fewer than ``max_annotations`` annotations in ``manifest``.

    Pass the whole training manifest, so "rare" means rare in the corpus. Labels with no
    annotations at all are not returned, and unmapped CoralNet labels are not counted.
    """
    totals = (
        manifest.mutate(coralnet_id=_.coralnet_id.cast("int64"))
        .join(ibis.memtable(labels[["coralnet_id", "mermaid_label"]]), "coralnet_id")
        .filter(_.mermaid_label.notnull())  # noqa: PD004 — ibis API, not pandas
        .group_by("mermaid_label")
        .agg(total=_.count())
    ).to_pandas()
    return set(totals.loc[totals["total"] < max_annotations, "mermaid_label"])


def load_label_mappings(path: Path | None) -> dict[str, dict]:
    """CoralNet label mappings keyed by id string, from a CSV snapshot or the MERMAID API.

    Raises:
        ValueError: if no mapping carries a growth form. The API fetch falls back to a
            committed snapshot with benthic attributes only; without growth forms the
            growth-form tier and the manifest's growth-form columns would silently be empty.
    """
    if path is None:
        # Imported here because label_mapping pulls in torch, which selection does not need.
        from mermaidseg.dataset_reconciliation.label_mapping import (  # noqa: PLC0415
            fetch_coralnet_label_mappings,
        )

        mappings = dict(fetch_coralnet_label_mappings())
    else:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        mappings = {row["provider_id"]: row for row in table.to_dict("records")}
    if not any(m.get("growth_form_name") for m in mappings.values()):
        raise ValueError(
            "No label mapping carries a growth form. The MERMAID API was probably unreachable; "
            "retry, or pass a saved copy of the mappings."
        )
    return mappings


def summarise_candidates(
    manifest: ibis.Table,
    labels: pd.DataFrame,
    local_manifest: ibis.Table,
    private_sources: Iterable[int],
    config: TopUpConfig,
) -> Candidates:
    """Reduce the annotation-level manifest to per-image tables for the tier selectors.

    Args:
        manifest: Training manifest rows with [source_id, image_id, coralnet_id, load_width,
            load_height, uses_resized_image].
        labels: Output of :func:`build_label_table`.
        local_manifest: Annotation rows of the images already on disk, with
            [source_id, image_id, coralnet_id].
        private_sources: Source ids that cannot be downloaded; their images are not candidates.
        config: Selection settings.

    Label rarity is measured over the whole manifest, including local and private images, so
    "rare" means rare in the corpus rather than rare among what is left to download.
    """
    if labels["coralnet_id"].duplicated().any():
        # A repeated id would multiply every annotation that carries it in the joins below.
        raise ValueError("The label table has more than one row for a coralnet_id.")
    manifest = manifest.mutate(
        source_id=_.source_id.cast("int64"), coralnet_id=_.coralnet_id.cast("int64")
    )
    local_manifest = local_manifest.mutate(
        source_id=_.source_id.cast("int64"), coralnet_id=_.coralnet_id.cast("int64")
    )

    rare_labels = rare_mermaid_labels(manifest, labels, config.rare_label_max_annotations)
    label_table = ibis.memtable(labels.assign(is_rare=labels["mermaid_label"].isin(rare_labels)))

    local_images = local_manifest.select(IMAGE_KEYS).distinct()
    local_annotations = local_manifest.join(label_table, "coralnet_id")
    local_class_counts = _local_counts(local_annotations, "trained_class")
    local_growth_form_counts = _local_counts(local_annotations, "growth_form")
    local_source_ids = {int(s) for s in local_images.source_id.to_pandas().unique()}

    candidates = manifest.anti_join(local_images, IMAGE_KEYS)
    private = sorted({int(s) for s in private_sources})
    if private:
        candidates = candidates.filter(~_.source_id.isin(private))
    annotations = candidates.join(label_table, "coralnet_id", how="left")

    images = (
        annotations.group_by(IMAGE_KEYS)
        .agg(
            load_width=_.load_width.max().cast("int64"),
            load_height=_.load_height.max().cast("int64"),
            uses_resized_image=_.uses_resized_image.any(),
            n_points=_.count(),
            n_hard_coral=_.is_hard_coral.fill_null(False).cast("int64").sum(),
            n_bleached=_.is_bleached.fill_null(False).cast("int64").sum(),
            n_rare=_.is_rare.fill_null(False).cast("int64").sum(),
        )
        .order_by(IMAGE_KEYS)
    ).to_pandas()

    trained_classes = set(labels["trained_class"].dropna())
    growth_forms = set(labels["growth_form"].dropna())
    short_classes = {
        c for c in trained_classes if local_class_counts.get(c, 0) < config.top_up_target
    }
    short_growth_forms = {
        g for g in growth_forms if local_growth_form_counts.get(g, 0) < config.top_up_target
    }

    return Candidates(
        images=images,
        class_counts=_counts_by_key(annotations, "trained_class", short_classes),
        growth_form_counts=_counts_by_key(annotations, "growth_form", short_growth_forms),
        local_class_counts=local_class_counts,
        local_growth_form_counts=local_growth_form_counts,
        local_source_ids=local_source_ids,
    )


# --- tier selectors (pandas) -----------------------------------------------------------------


def estimate_bytes(images: pd.DataFrame) -> pd.Series:
    """Estimated size on disk from the loaded dimensions and whether the image is resized."""
    megapixels = images["load_width"] * images["load_height"] / 1e6
    rate = np.where(
        images["uses_resized_image"], MB_PER_MEGAPIXEL_RESIZED, MB_PER_MEGAPIXEL_ORIGINAL
    )
    return (megapixels * rate * 1e6).round().astype("int64")


def _empty_frame(**extra_columns: str) -> pd.DataFrame:
    """An empty selection with the same key dtypes as a non-empty one."""
    dtypes = {"source_id": "int64", "image_id": "object", **extra_columns}
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()})


def _seeded_order(images: pd.DataFrame, seed: int) -> pd.Series:
    """A reproducible pseudo-random sort key per image (md5, so it is stable across versions)."""
    keys = str(seed) + ":" + images["source_id"].astype(str) + ":" + images["image_id"].astype(str)
    return keys.map(lambda key: hashlib.md5(key.encode()).hexdigest())  # noqa: S324


def _sample_per_source(images: pd.DataFrame, cap: pd.Series | int, seed: int) -> pd.DataFrame:
    """Seeded sample of up to ``cap`` images per source, ordered round-robin across sources.

    Round-robin means the first rows hold one image from every source, the next rows a second
    image, and so on, so cutting the list short trims every source evenly.
    """
    ordered = images.assign(_order=_seeded_order(images, seed), _cap=cap)
    ordered = ordered.sort_values(["source_id", "_order"])
    ordered["_position"] = ordered.groupby("source_id").cumcount()
    kept = ordered[ordered["_position"] < ordered["_cap"]]
    return kept.sort_values(["_position", "_order"])[IMAGE_KEYS].reset_index(drop=True)


def select_rare_labels(images: pd.DataFrame) -> pd.DataFrame:
    """Every image with at least one rare-label point, richest first."""
    rare = images[images["n_rare"] > 0]
    ordered = rare.sort_values(["n_rare", *IMAGE_KEYS], ascending=[False, True, True])
    return ordered[IMAGE_KEYS].reset_index(drop=True)


def select_bleaching(images: pd.DataFrame, per_source: int) -> pd.DataFrame:
    """The ``per_source`` images richest in bleaching points from each source that has any."""
    bleached = images[images["n_bleached"] > 0]
    ranked = bleached.sort_values(
        ["source_id", "n_bleached", "image_id"], ascending=[True, False, True]
    )
    kept = ranked[ranked.groupby("source_id").cumcount() < per_source]
    ordered = kept.sort_values(["n_bleached", *IMAGE_KEYS], ascending=[False, True, True])
    return ordered[IMAGE_KEYS].reset_index(drop=True)


def score_candidates(counts: pd.DataFrame) -> pd.Series:
    """Rank images for a top-up: higher scores are taken first.

    ``counts`` has one row per (image, key) with ``n`` (points of that key in the image) and
    ``n_points`` (all points in the image).

    Baseline: the raw number of points of the key, so the images that close the gap fastest go
    first. That favours densely annotated images and sources. Alternatives worth trying:
    ``n / n_points`` (images dominated by the key), or ``n * log(n_points)`` style blends.
    """
    return counts["n"]


def select_top_up(
    counts: pd.DataFrame,
    local_counts: Mapping[str, int],
    target: int,
    per_source: int,
    score_fn: ScoreFn = score_candidates,
) -> pd.DataFrame:
    """For each key short of ``target`` local annotations, take images until it gets there.

    At most ``per_source`` images are taken per (key, source) so one source cannot supply a
    whole class. Keys are filled independently: an image chosen for one key also adds points to
    others, which this does not credit, so the selection slightly overshoots.

    Returns [source_id, image_id, key], ordered key by key with the largest gap first.
    """
    if counts.empty:
        return _empty_frame(key="object")
    need = {key: target - int(local_counts.get(key, 0)) for key in counts["key"].unique()}
    need = {key: gap for key, gap in need.items() if gap > 0}
    short = counts[counts["key"].isin(list(need))].copy()
    short["_score"] = score_fn(short)
    short["_need"] = short["key"].map(need)
    short = short.sort_values(
        ["_need", "key", "_score", *IMAGE_KEYS], ascending=[False, True, False, True, True]
    )
    short = short[short.groupby(["key", "source_id"]).cumcount() < per_source]
    gained_before = short.groupby("key")["n"].cumsum() - short["n"]
    kept = short[gained_before < short["_need"]]
    return kept[[*IMAGE_KEYS, "key"]].reset_index(drop=True)


def select_geography(
    images: pd.DataFrame, sources: pd.DataFrame, config: TopUpConfig
) -> pd.DataFrame:
    """A per-source sample whose size depends on the source's region.

    Sources without a region are skipped. In regions listed in ``config.region_caps`` images are
    sampled at random. In every other region only images with at least one hard coral point are
    eligible, so a region with no hard coral contributes nothing.
    """
    regions = sources[["source_id", "region"]].drop_duplicates("source_id")
    located = images.merge(regions, on="source_id", how="inner")
    located = located[located["region"].notna()]
    is_reef_region = located["region"].isin(list(config.region_caps))
    eligible = located[is_reef_region | (located["n_hard_coral"] > 0)]
    cap = eligible["region"].map(config.region_caps).fillna(config.hard_coral_only_cap)
    return _sample_per_source(eligible, cap.astype("int64"), config.seed)


def select_whitelist(
    images: pd.DataFrame,
    whitelist_sources: Iterable[int],
    local_source_ids: Iterable[int],
    per_source: int,
    seed: int,
) -> pd.DataFrame:
    """A per-source sample from whitelisted sources that have no local images yet."""
    wanted = {int(s) for s in whitelist_sources} - {int(s) for s in local_source_ids}
    return _sample_per_source(images[images["source_id"].isin(list(wanted))], per_source, seed)


def assemble_targets(
    selections: Mapping[str, pd.DataFrame], images: pd.DataFrame, budget_bytes: int
) -> pd.DataFrame:
    """Merge tier selections into one ordered, de-duplicated, budget-capped target list.

    ``selections`` maps tier name to its images in priority order; tiers are taken in mapping
    order. An image keeps the first tier that chose it, and ``all_tiers`` lists every tier that
    did. The list is cut where the running size estimate would pass ``budget_bytes``.
    """
    stacked = pd.concat(
        [
            chosen[IMAGE_KEYS].drop_duplicates().assign(tier=tier)
            for tier, chosen in selections.items()
        ],
        ignore_index=True,
    )
    all_tiers = stacked.groupby(IMAGE_KEYS, sort=False)["tier"].agg(",".join).rename("all_tiers")
    targets = (
        stacked.drop_duplicates(IMAGE_KEYS, keep="first")
        .merge(images, on=IMAGE_KEYS, how="left", validate="one_to_one")
        .merge(all_tiers, on=IMAGE_KEYS, how="left")
    )
    if targets["load_width"].isna().any():
        raise ValueError("A selected image is not in the image table.")
    targets["priority"] = np.arange(len(targets))
    targets["est_bytes"] = estimate_bytes(targets)
    targets["cum_est_bytes"] = targets["est_bytes"].cumsum()
    return targets[targets["cum_est_bytes"] <= budget_bytes].reset_index(drop=True)


def select_targets(
    candidates: Candidates,
    sources: pd.DataFrame,
    whitelist_sources: Iterable[int],
    config: TopUpConfig,
    budget_bytes: int,
) -> pd.DataFrame:
    """Run every tier and assemble the target list."""
    point_totals = candidates.images[[*IMAGE_KEYS, "n_points"]]
    selections = {
        "rare_labels": select_rare_labels(candidates.images),
        "bleaching": select_bleaching(candidates.images, config.bleaching_per_source),
        "growth_forms": select_top_up(
            candidates.growth_form_counts.merge(point_totals, on=IMAGE_KEYS),
            candidates.local_growth_form_counts,
            config.top_up_target,
            config.top_up_per_source,
        ),
        "class_top_up": select_top_up(
            candidates.class_counts.merge(point_totals, on=IMAGE_KEYS),
            candidates.local_class_counts,
            config.top_up_target,
            config.top_up_per_source,
        ),
        "geography": select_geography(candidates.images, sources, config),
        "whitelist": select_whitelist(
            candidates.images,
            whitelist_sources,
            candidates.local_source_ids,
            config.whitelist_per_source,
            config.seed,
        ),
    }
    targets = assemble_targets(selections, candidates.images, budget_bytes)
    region = sources[["source_id", "region"]].drop_duplicates("source_id")
    return targets.merge(region, on="source_id", how="left")
