"""Unit tests for the local CoralNet subset manifest."""

from __future__ import annotations

from pathlib import Path

import ibis
import pandas as pd
import pytest

from mermaidseg.datasets.coralnet.preprocessing.local_manifest import (
    MANIFEST_COLUMNS,
    build_subset_manifest,
)
from mermaidseg.datasets.coralnet.preprocessing.local_topup import (
    load_label_mappings,
    rare_mermaid_labels,
)
from mermaidseg.datasets.coralnet.scraper.local_download import local_image_path

LABELS = pd.DataFrame(
    {
        "coralnet_id": [1, 2, 3, 4],
        "mermaid_label": ["Acropora", "Halimeda", None, "Bleached coral"],
        "growth_form": ["Branching", "Branching", None, None],
        "trained_class": ["acropora", "macroalgae", None, "bleached coral"],
        "root_category": ["hard coral", "macroalgae", None, "hard coral"],
        "is_hard_coral": [True, False, False, True],
        "is_bleached": [False, False, True, True],
    }
)


def _manifest(rows: list[tuple[int, str, int]]) -> ibis.Table:
    """Training-manifest rows from (source_id, image_id, coralnet_id) triples."""
    frame = pd.DataFrame(rows, columns=["source_id", "image_id", "coralnet_id"])
    frame["row"] = range(len(frame))
    frame["col"] = range(100, 100 + len(frame))
    frame["image_s3_key"] = (
        "dev/images/s" + frame["source_id"].astype(str) + "/" + frame["image_id"]
    )
    frame["uses_resized_image"] = True
    return ibis.memtable(frame)


def _saved(rows: list[tuple[int, str, str, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["source_id", "image_id", "tier", "region"])


def test_build_subset_manifest_keeps_every_point_of_saved_images_only():
    manifest = _manifest([(7, "10", 1), (7, "10", 3), (7, "11", 2), (8, "20", 9)])
    saved = _saved([(7, "10", "bleaching", "Tropical Atlantic"), (8, "20", "geography", None)])

    out = build_subset_manifest(manifest, saved, LABELS, rare_labels={"Acropora"})

    assert list(out.columns) == MANIFEST_COLUMNS
    assert sorted(zip(out["image_id"], out["coralnet_id"], strict=True)) == [
        ("10", "1"),
        ("10", "3"),
        ("20", "9"),
    ]
    by_label = out.set_index("coralnet_id")
    # Mapped hard coral with a growth form.
    acropora = by_label.loc["1"]
    assert acropora["mermaid_label"] == "Acropora"
    assert acropora["growth_form_name"] == "Branching"
    assert acropora["is_coral_growth_form"]
    assert acropora["is_hard_coral"]
    assert acropora["is_rare_label"]
    assert acropora["tier"] == "bleaching"
    assert acropora["region"] == "Tropical Atlantic"
    # Unmapped label: the row is kept, and the name-based bleaching flag survives.
    unmapped = by_label.loc["3"]
    assert pd.isna(unmapped["mermaid_label"])
    assert unmapped["is_bleached"]
    assert not unmapped["is_coral_growth_form"]
    assert not unmapped["is_rare_label"]
    # A CoralNet id missing from the label table gets false flags, not nulls.
    unknown = by_label.loc["9"]
    assert pd.isna(unknown["mermaid_label"])
    assert not unknown["is_hard_coral"]
    assert not unknown["is_bleached"]
    assert pd.isna(unknown["region"])


def test_growth_form_on_a_non_coral_label_is_not_a_coral_growth_form():
    out = build_subset_manifest(
        _manifest([(7, "10", 2)]), _saved([(7, "10", "geography", "x")]), LABELS, rare_labels=[]
    )

    assert out.loc[0, "growth_form_name"] == "Branching"
    assert not out.loc[0, "is_coral_growth_form"]


def test_local_path_matches_where_the_downloader_saves():
    out = build_subset_manifest(
        _manifest([(7, "10", 1)]), _saved([(7, "10", "geography", "x")]), LABELS, rare_labels=[]
    )

    assert Path(out.loc[0, "local_path"]) == local_image_path(Path(), 7, "10")


def test_build_subset_manifest_rejects_a_saved_image_without_annotations():
    with pytest.raises(ValueError, match="1 saved images have no annotation rows"):
        build_subset_manifest(
            _manifest([(7, "10", 1)]),
            _saved([(7, "10", "geography", "x"), (7, "99", "geography", "x")]),
            LABELS,
            rare_labels=[],
        )


def test_build_subset_manifest_rejects_repeated_keys():
    manifest = _manifest([(7, "10", 1)])
    saved = _saved([(7, "10", "geography", "x")])

    with pytest.raises(ValueError, match="more than one row for a coralnet_id"):
        build_subset_manifest(manifest, saved, pd.concat([LABELS, LABELS]), rare_labels=[])
    with pytest.raises(ValueError, match="lists an image more than once"):
        build_subset_manifest(manifest, pd.concat([saved, saved]), LABELS, rare_labels=[])


def test_rare_mermaid_labels_counts_annotations_over_the_whole_manifest():
    manifest = _manifest([(7, "10", 1), (7, "11", 1), (8, "20", 1), (8, "20", 2), (8, "21", 3)])

    assert rare_mermaid_labels(manifest, LABELS, max_annotations=3) == {"Halimeda"}
    assert rare_mermaid_labels(manifest, LABELS, max_annotations=4) == {"Acropora", "Halimeda"}


def test_load_label_mappings_reads_a_csv_snapshot(tmp_path):
    path = tmp_path / "mappings.csv"
    pd.DataFrame(
        {
            "provider_id": ["82", "83"],
            "benthic_attribute_name": ["Acropora", "Sand"],
            "growth_form_name": ["Branching", ""],
        }
    ).to_csv(path, index=False)

    mappings = load_label_mappings(path)

    assert mappings["82"]["growth_form_name"] == "Branching"
    assert mappings["83"]["benthic_attribute_name"] == "Sand"


def test_load_label_mappings_rejects_mappings_without_growth_forms(tmp_path):
    path = tmp_path / "mappings.csv"
    pd.DataFrame(
        {"provider_id": ["82"], "benthic_attribute_name": ["Acropora"], "growth_form_name": [""]}
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="No label mapping carries a growth form"):
        load_label_mappings(path)
