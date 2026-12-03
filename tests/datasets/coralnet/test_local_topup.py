"""Unit tests for the local CoralNet top-up selection."""

from __future__ import annotations

import ibis
import pandas as pd
import pytest

from mermaidseg.datasets.coralnet.preprocessing.local_topup import (
    Candidates,
    TopUpConfig,
    assemble_targets,
    build_label_table,
    estimate_bytes,
    parse_unmapped_label_names,
    root_category,
    score_candidates,
    select_bleaching,
    select_geography,
    select_rare_labels,
    select_targets,
    select_top_up,
    select_whitelist,
    summarise_candidates,
)

HIERARCHY = {
    "acropora millepora": "acropora",
    "acropora": "acroporidae",
    "acroporidae": "hard coral",
    "bleached coral": "hard coral",
    "halimeda": "macroalgae",
}


def _images(rows: list[dict]) -> pd.DataFrame:
    """Image-level frame with the columns the tier selectors read, defaulted to zero."""
    defaults = {
        "load_width": 2048,
        "load_height": 1536,
        "uses_resized_image": True,
        "n_points": 10,
        "n_hard_coral": 0,
        "n_bleached": 0,
        "n_rare": 0,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_root_category_walks_to_root():
    assert root_category("Acropora millepora", HIERARCHY) == "hard coral"
    assert root_category("Hard coral", HIERARCHY) == "hard coral"
    assert root_category("Halimeda", HIERARCHY) == "macroalgae"
    assert root_category(None, HIERARCHY) is None


def test_root_category_stops_on_a_cycle():
    assert root_category("a", {"a": "b", "b": "a"}) in {"a", "b"}


def test_parse_unmapped_label_names_reads_table_rows_only():
    text = "\n".join(
        [
            "# Unmapped CoralNet labels",
            "| coralnet_id | name | short code | annotations | train | val | sources |",
            "|---|---|---|---|---|---|---|",
            "| 6911 | Not coral | NC | 1,797,645 | 1,748,808 | 48,837 | 57 |",
            "| 8365 | Condition_Fully Bleached | CFB | 4,844 | 4,844 | 0 | 2 |",
        ]
    )
    assert parse_unmapped_label_names(text) == {
        "6911": "Not coral",
        "8365": "Condition_Fully Bleached",
    }


def test_build_label_table_derives_flags():
    coverage = pd.DataFrame(
        {
            "coralnet_id": ["1", "2", "3", "4"],
            "final_target": ["acropora", "hard coral", None, "halimeda"],
        }
    )
    mappings = {
        "1": {
            "benthic_attribute_name": "Acropora millepora",
            "growth_form_name": "Branching",
            "provider_label": "A. millepora (branching)",
        },
        "2": {
            "benthic_attribute_name": "Bleached coral",
            "growth_form_name": None,
            "provider_label": "BL",
        },
        "4": {
            "benthic_attribute_name": "Halimeda",
            "growth_form_name": "",
            "provider_label": "Halimeda",
        },
    }
    labels = build_label_table(
        coverage, mappings, HIERARCHY, unmapped_names={"3": "Bleached Colpophyllia natans"}
    ).set_index("coralnet_id")

    assert labels.loc[1, "mermaid_label"] == "Acropora millepora"
    assert labels.loc[1, "growth_form"] == "Branching"
    assert labels.loc[1, "trained_class"] == "acropora"
    assert bool(labels.loc[1, "is_hard_coral"]) is True
    assert bool(labels.loc[1, "is_bleached"]) is False
    # Mapped to the bleaching attribute: bleached, still hard coral, trains as hard coral.
    assert bool(labels.loc[2, "is_bleached"]) is True
    assert bool(labels.loc[2, "is_hard_coral"]) is True
    # Unmapped, but the CoralNet label name says bleached.
    assert labels.loc[3, "mermaid_label"] is None
    assert labels.loc[3, "trained_class"] is None
    assert bool(labels.loc[3, "is_bleached"]) is True
    assert bool(labels.loc[3, "is_hard_coral"]) is False
    # Empty growth form string is treated as missing.
    assert labels.loc[4, "growth_form"] is None
    assert bool(labels.loc[4, "is_hard_coral"]) is False


def test_estimate_bytes_uses_megapixels_and_resize_flag():
    images = _images(
        [
            {"source_id": 1, "image_id": "a", "load_width": 2000, "load_height": 1000},
            {
                "source_id": 1,
                "image_id": "b",
                "load_width": 1000,
                "load_height": 1000,
                "uses_resized_image": False,
            },
        ]
    )
    assert estimate_bytes(images).tolist() == [970_000, 348_000]


def test_summarise_candidates_excludes_local_and_private_and_counts_flags():
    labels = pd.DataFrame(
        {
            "coralnet_id": [1, 2, 3],
            "mermaid_label": ["Acropora", "Bleached coral", "Halomitra"],
            "growth_form": ["Branching", None, None],
            "trained_class": ["acropora", "hard coral", "hard coral"],
            "root_category": ["hard coral", "hard coral", "hard coral"],
            "is_hard_coral": [True, True, True],
            "is_bleached": [False, True, False],
        }
    )
    rows = [
        # image a (source 10): two Acropora points and one unknown label (id 99)
        (10, "a", 1),
        (10, "a", 1),
        (10, "a", 99),
        # image b (source 10): bleached + the rare label
        (10, "b", 2),
        (10, "b", 3),
        # image c (source 10): already local
        (10, "c", 1),
        # image d (source 20): private source; its points still count towards label totals
        (20, "d", 1),
        (20, "d", 2),
    ]
    manifest = ibis.memtable(
        pd.DataFrame(rows, columns=["source_id", "image_id", "coralnet_id"]).assign(
            load_width=2048, load_height=1536, uses_resized_image=True
        )
    )
    local_manifest = ibis.memtable(
        pd.DataFrame({"source_id": [10, 10], "image_id": ["c", "c"], "coralnet_id": ["1", "2"]})
    )

    candidates = summarise_candidates(
        manifest,
        labels,
        local_manifest,
        private_sources=[20],
        config=TopUpConfig(rare_label_max_annotations=2, top_up_target=5),
    )

    images = candidates.images.set_index("image_id")
    assert sorted(images.index) == ["a", "b"]
    assert images.loc["a", "n_points"] == 3
    assert images.loc["a", "n_hard_coral"] == 2
    assert images.loc["b", "n_bleached"] == 1
    # In the whole manifest "Halomitra" has 1 annotation (< 2, rare); "Bleached coral" has 2
    # and "Acropora" has 4, so neither is rare.
    assert images.loc["b", "n_rare"] == 1
    assert images.loc["a", "n_rare"] == 0

    assert candidates.local_class_counts == {"acropora": 1, "hard coral": 1}
    assert candidates.local_growth_form_counts == {"Branching": 1}
    assert candidates.local_source_ids == {10}

    class_counts = candidates.class_counts.set_index(["image_id", "key"])["n"].to_dict()
    assert class_counts == {("a", "acropora"): 2, ("b", "hard coral"): 2}
    gf_counts = candidates.growth_form_counts.set_index(["image_id", "key"])["n"].to_dict()
    assert gf_counts == {("a", "Branching"): 2}


def test_select_rare_labels_takes_every_image_with_a_rare_label():
    images = _images(
        [
            {"source_id": 1, "image_id": "a", "n_rare": 0},
            {"source_id": 1, "image_id": "b", "n_rare": 1},
            {"source_id": 2, "image_id": "c", "n_rare": 3},
        ]
    )
    assert select_rare_labels(images)["image_id"].tolist() == ["c", "b"]


def test_select_bleaching_keeps_richest_images_per_source():
    images = _images(
        [
            {"source_id": 1, "image_id": "a", "n_bleached": 5},
            {"source_id": 1, "image_id": "b", "n_bleached": 9},
            {"source_id": 1, "image_id": "c", "n_bleached": 1},
            {"source_id": 2, "image_id": "d", "n_bleached": 2},
            {"source_id": 2, "image_id": "e", "n_bleached": 0},
        ]
    )
    selected = select_bleaching(images, per_source=2)
    assert selected["image_id"].tolist() == ["b", "a", "d"]


def test_select_top_up_stops_at_target_and_caps_per_source():
    counts = pd.DataFrame(
        {
            "source_id": [1, 1, 1, 2, 2, 3],
            "image_id": ["a", "b", "c", "d", "e", "f"],
            "key": ["x", "x", "x", "x", "x", "y"],
            "n": [10, 9, 8, 7, 1, 50],
            "n_points": [10, 10, 10, 10, 10, 50],
        }
    )
    selected = select_top_up(
        counts,
        local_counts={"x": 80, "y": 100},
        target=100,
        per_source=2,
        score_fn=score_candidates,
    )
    # Class y is already at target. Class x needs 20: a (10) + b (9) = 19 < 20, so one more is
    # taken; c is over the per-source cap of 2, so it is d.
    assert selected["image_id"].tolist() == ["a", "b", "d"]
    assert set(selected["key"]) == {"x"}


def test_select_top_up_uses_the_score_function():
    counts = pd.DataFrame(
        {
            "source_id": [1, 2],
            "image_id": ["a", "b"],
            "key": ["x", "x"],
            "n": [10, 5],
            "n_points": [100, 5],
        }
    )

    def purity(frame: pd.DataFrame) -> pd.Series:
        return frame["n"] / frame["n_points"]

    selected = select_top_up(counts, local_counts={}, target=3, per_source=5, score_fn=purity)
    assert selected["image_id"].tolist() == ["b"]


def test_select_geography_applies_caps_and_the_hard_coral_rule():
    sources = pd.DataFrame(
        {
            "source_id": [1, 2, 3, 4],
            "region": ["Western Indo-Pacific", "Temperate Australasia", "Arctic", None],
        }
    )
    images = _images(
        [{"source_id": 1, "image_id": f"w{i}"} for i in range(5)]
        + [
            {"source_id": 2, "image_id": "t-coral", "n_hard_coral": 3},
            {"source_id": 2, "image_id": "t-kelp"},
            {"source_id": 3, "image_id": "arctic"},
            {"source_id": 4, "image_id": "unlocated", "n_hard_coral": 9},
        ]
    )
    config = TopUpConfig(region_caps={"Western Indo-Pacific": 3}, hard_coral_only_cap=50, seed=7)

    selected = select_geography(images, sources, config)

    by_source = selected.groupby("source_id")["image_id"].apply(sorted).to_dict()
    assert len(by_source[1]) == 3  # reef region: random images up to the cap
    assert by_source[2] == ["t-coral"]  # low-coral region: hard-coral images only
    assert 3 not in by_source  # no hard coral in the region: dropped
    assert 4 not in by_source  # unlocated: dropped

    again = select_geography(images, sources, config)
    assert selected["image_id"].tolist() == again["image_id"].tolist()
    reef_picks = {
        seed: frozenset(
            select_geography(
                images, sources, TopUpConfig(region_caps={"Western Indo-Pacific": 3}, seed=seed)
            ).query("source_id == 1")["image_id"]
        )
        for seed in range(8)
    }
    assert len(set(reef_picks.values())) > 1  # the seed changes which images are sampled
    assert all(len(picks) == 3 for picks in reef_picks.values())


def test_select_geography_orders_round_robin_across_sources():
    sources = pd.DataFrame(
        {"source_id": [1, 2], "region": ["Western Indo-Pacific", "Western Indo-Pacific"]}
    )
    images = _images(
        [{"source_id": 1, "image_id": f"a{i}"} for i in range(3)]
        + [{"source_id": 2, "image_id": f"b{i}"} for i in range(3)]
    )
    selected = select_geography(
        images, sources, TopUpConfig(region_caps={"Western Indo-Pacific": 3})
    )
    # Rows come in rounds of one image per source, so a budget cut trims every source evenly.
    assert [set(selected["source_id"].iloc[i : i + 2]) for i in (0, 2, 4)] == [{1, 2}] * 3


def test_select_whitelist_skips_sources_already_local():
    images = _images(
        [{"source_id": 1, "image_id": f"a{i}"} for i in range(4)]
        + [{"source_id": 2, "image_id": "b0"}, {"source_id": 3, "image_id": "c0"}]
    )
    selected = select_whitelist(
        images, whitelist_sources=[1, 2], local_source_ids={2}, per_source=2, seed=0
    )
    assert set(selected["source_id"]) == {1}
    assert len(selected) == 2


def test_assemble_targets_first_tier_wins_and_budget_cuts_from_the_end():
    images = _images(
        [
            {"source_id": 1, "image_id": "a", "load_width": 1000, "load_height": 1000},
            {"source_id": 1, "image_id": "b", "load_width": 1000, "load_height": 1000},
            {"source_id": 1, "image_id": "c", "load_width": 1000, "load_height": 1000},
        ]
    )
    keys = ["source_id", "image_id"]
    selections = {
        "rare_labels": images.loc[images["image_id"].isin(["b"]), keys],
        "geography": images.loc[images["image_id"].isin(["a", "b", "c"]), keys],
    }

    targets = assemble_targets(selections, images, budget_bytes=10**12)
    assert targets["image_id"].tolist() == ["b", "a", "c"]
    assert targets["tier"].tolist() == ["rare_labels", "geography", "geography"]
    assert targets.loc[targets["image_id"] == "b", "all_tiers"].item() == "rare_labels,geography"
    assert targets["priority"].tolist() == [0, 1, 2]
    assert targets["est_bytes"].tolist() == [485_000] * 3

    capped = assemble_targets(selections, images, budget_bytes=1_000_000)
    assert capped["image_id"].tolist() == ["b", "a"]


def test_assemble_targets_rejects_images_missing_from_the_image_table():
    images = _images([{"source_id": 1, "image_id": "a"}])
    stray = pd.DataFrame({"source_id": [9], "image_id": ["zzz"]})
    with pytest.raises(ValueError, match="not in the image table"):
        assemble_targets({"rare_labels": stray}, images, budget_bytes=10**12)


def test_select_geography_ignores_duplicate_source_rows():
    sources = pd.DataFrame({"source_id": [1, 1], "region": ["Western Indo-Pacific"] * 2})
    images = _images([{"source_id": 1, "image_id": f"a{i}"} for i in range(4)])
    selected = select_geography(
        images, sources, TopUpConfig(region_caps={"Western Indo-Pacific": 3})
    )
    assert len(selected) == 3
    assert selected["image_id"].is_unique


def test_select_top_up_fills_the_largest_gap_first_and_handles_unknown_keys():
    counts = pd.DataFrame(
        {
            "source_id": [1, 2, 3],
            "image_id": ["a", "b", "c"],
            "key": ["small-gap", "big-gap", "big-gap"],
            "n": [5, 5, 5],
            "n_points": [10, 10, 10],
        }
    )
    # "big-gap" is absent from the local counts, so it needs the full target.
    selected = select_top_up(counts, local_counts={"small-gap": 8}, target=10, per_source=5)
    assert selected["key"].tolist() == ["big-gap", "big-gap", "small-gap"]


def test_select_top_up_returns_typed_empty_frame():
    counts = pd.DataFrame(columns=["source_id", "image_id", "key", "n", "n_points"])
    selected = select_top_up(counts, local_counts={}, target=10, per_source=5)
    assert selected.empty
    assert str(selected["source_id"].dtype) == "int64"


def test_summarise_candidates_rejects_duplicate_label_ids():
    labels = pd.DataFrame(
        {
            "coralnet_id": [1, 1],
            "mermaid_label": ["Acropora", "Acropora"],
            "growth_form": [None, None],
            "trained_class": ["acropora", "acropora"],
            "root_category": ["hard coral", "hard coral"],
            "is_hard_coral": [True, True],
            "is_bleached": [False, False],
        }
    )
    manifest = ibis.memtable(
        pd.DataFrame(
            {
                "source_id": [1],
                "image_id": ["a"],
                "coralnet_id": [1],
                "load_width": [10],
                "load_height": [10],
                "uses_resized_image": [True],
            }
        )
    )
    with pytest.raises(ValueError, match="more than one row"):
        summarise_candidates(manifest, labels, manifest, [], TopUpConfig())


def test_assemble_targets_lists_a_tier_once_per_image():
    images = _images([{"source_id": 1, "image_id": "a"}])
    twice = pd.DataFrame({"source_id": [1, 1], "image_id": ["a", "a"], "key": ["x", "y"]})
    targets = assemble_targets({"class_top_up": twice}, images, budget_bytes=10**12)
    assert targets["all_tiers"].tolist() == ["class_top_up"]


def test_select_targets_runs_every_tier_and_adds_region():
    images = _images(
        [
            {"source_id": 1, "image_id": "rare", "n_rare": 1},
            {"source_id": 1, "image_id": "bleached", "n_bleached": 2},
            {"source_id": 1, "image_id": "plain"},
            {"source_id": 2, "image_id": "whitelisted"},
        ]
    )
    counts = pd.DataFrame({"source_id": [1], "image_id": ["plain"], "key": ["acropora"], "n": [4]})
    candidates = Candidates(
        images=images,
        class_counts=counts,
        growth_form_counts=counts.iloc[0:0],
        local_class_counts={},
        local_growth_form_counts={},
        local_source_ids=set(),
    )
    sources = pd.DataFrame({"source_id": [1, 2], "region": ["Western Indo-Pacific", None]})

    targets = select_targets(
        candidates, sources, whitelist_sources=[2], config=TopUpConfig(), budget_bytes=10**12
    )

    assert targets.set_index("image_id")["tier"].to_dict() == {
        "rare": "rare_labels",
        "bleached": "bleaching",
        "plain": "class_top_up",
        "whitelisted": "whitelist",
    }
    assert targets["priority"].tolist() == [0, 1, 2, 3]
    assert targets.set_index("image_id")["region"].isna().to_dict() == {
        "rare": False,
        "bleached": False,
        "plain": False,
        "whitelisted": True,
    }
