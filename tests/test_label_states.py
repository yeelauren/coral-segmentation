"""Tests for the taxon and bleaching state of CoralNet labels."""

from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import pandas as pd
import pytest

from mermaidseg.dataset_reconciliation.label_states import (
    FALSE,
    NOT_BLEACHED_SUFFIX,
    TRUE,
    UNKNOWN,
    binary_scores,
    bleached_lookup,
    class_name_map,
    load_label_states,
    tracked_not_bleached,
)

HIERARCHY = {
    "pocillopora": "pocilloporidae",
    "pocilloporidae": "hard coral",
    "porites": "poritidae",
    "porites lobata": "porites",
    "poritidae": "hard coral",
    "hard coral": None,
    "sinularia": "soft coral",
    "soft coral": None,
    "sand": "bare substrate",
    "bare substrate": None,
}
# 1 Pocillopora, 2 Porites lobata, 3 Sand, 4 Sinularia, 5 unmapped,
# 10 Bleached Pocillopora, 11 Bleached Hard Coral
TAXON = {
    1: "pocillopora",
    2: "porites lobata",
    3: "sand",
    4: "sinularia",
    10: "pocillopora",
    11: "hard coral",
}


@pytest.fixture
def states(tmp_path):
    path = tmp_path / "states.csv"
    path.write_text(
        "coralnet_id,coralnet_name,taxon,bleached\n"
        "10,Bleached Pocillopora,Pocillopora,true\n"
        "11,Bleached Hard Coral, Hard coral ,TRUE\n"
    )
    return load_label_states(path)


def test_load_label_states_normalises_and_rejects_bad_tables(tmp_path, states):
    assert states["taxon"].tolist() == ["pocillopora", "hard coral"]
    assert states["bleached"].tolist() == [True, True]
    duplicate = tmp_path / "dup.csv"
    duplicate.write_text("coralnet_id,taxon,bleached\n10,porites,true\n10,porites,true\n")
    with pytest.raises(ValueError, match="more than once"):
        load_label_states(duplicate)
    short = tmp_path / "short.csv"
    short.write_text("coralnet_id,taxon\n10,porites\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_label_states(short)


def test_load_label_states_reads_flag_spellings_and_rejects_others(tmp_path):
    path = tmp_path / "flags.csv"
    path.write_text("coralnet_id,taxon,bleached\n1,porites,1\n2,porites,Yes\n3,porites,false\n")
    assert load_label_states(path)["bleached"].tolist() == [True, True, False]
    path.write_text("coralnet_id,taxon,bleached\n1,porites,maybe\n")
    with pytest.raises(ValueError, match="not true/false"):
        load_label_states(path)
    path.write_text("coralnet_id,taxon,bleached\n1,,true\n")
    with pytest.raises(ValueError, match="without a taxon"):
        load_label_states(path)


def test_generic_bleached_label_covers_only_its_own_root(states):
    # Source 4 records bleaching for soft coral only (label 12, in the table as soft coral).
    table = pd.concat(
        [states, pd.DataFrame({"coralnet_id": [12], "taxon": ["soft coral"], "bleached": [True]})]
    )
    taxon = {**TAXON, 12: "soft coral"}
    annotations = pd.DataFrame({"source_id": [4, 4, 4], "coralnet_id": [12, 4, 1]})
    tracked = tracked_not_bleached(annotations, taxon, HIERARCHY, table)
    assert tracked.tolist() == [False, True, False]


def test_bleached_attribute_missing_from_the_table_is_never_not_bleached(states):
    hierarchy = {**HIERARCHY, "bleached coral": "hard coral"}
    taxon = {**TAXON, 13: "bleached coral"}
    annotations = pd.DataFrame({"source_id": [2, 2, 2], "coralnet_id": [11, 13, 1]})
    tracked = tracked_not_bleached(annotations, taxon, hierarchy, states)
    assert tracked.tolist() == [False, False, True]


def test_tagger_partial_pickles_for_spawned_workers(states):
    tagger = partial(tracked_not_bleached, taxon_by_id=TAXON, hierarchy=HIERARCHY, states=states)
    restored = pickle.loads(pickle.dumps(tagger))
    annotations = pd.DataFrame({"source_id": [2, 2], "coralnet_id": [11, 1]})
    assert restored(annotations).tolist() == [False, True]


def test_not_bleached_needs_a_source_that_records_it_for_that_genus(states):
    annotations = pd.DataFrame(
        {
            # source 1 records bleached Pocillopora only; source 2 has a generic bleached
            # label; source 3 records nothing.
            "source_id": [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3],
            "coralnet_id": [10, 1, 2, 3, 11, 1, 2, 4, 5, 1, 2],
        }
    )
    tracked = tracked_not_bleached(annotations, TAXON, HIERARCHY, states)
    assert tracked.tolist() == [
        False,  # bleached itself
        True,  # Pocillopora where bleached Pocillopora is recorded
        False,  # Porites in that source: not recorded
        False,  # sand is not a coral
        False,  # bleached itself
        True,  # generic bleached hard coral label covers every hard coral of the source
        True,
        False,  # but not its soft corals
        False,  # unmapped label
        False,  # source records no bleaching
        False,
    ]


def test_class_name_map_applies_taxa_and_carries_suffixed_labels(states):
    base = {"1": "Pocillopora", "5": None, "10": "Bleached coral", "11": "Bleached coral"}
    names = ["1", "1" + NOT_BLEACHED_SUFFIX, "5", "5" + NOT_BLEACHED_SUFFIX, "10"]
    mapped = class_name_map(base, states, names)
    assert mapped["10"] == "pocillopora"
    assert mapped["11"] == "hard coral"
    assert mapped["1" + NOT_BLEACHED_SUFFIX] == "Pocillopora"
    assert "5" not in mapped
    assert "5" + NOT_BLEACHED_SUFFIX not in mapped


def test_bleached_lookup_has_three_states(states):
    global_id2source = {
        1: ("coralnet", "1"),
        2: ("coralnet", "1" + NOT_BLEACHED_SUFFIX),
        3: ("coralnet", "10"),
        5: ("coralnet", "3"),
    }
    table = bleached_lookup(global_id2source, states)
    assert table.shape == (6, 1)
    assert table[:, 0].tolist() == [UNKNOWN, UNKNOWN, FALSE, TRUE, UNKNOWN, UNKNOWN]


def test_binary_scores_on_a_known_ranking():
    scores = binary_scores(np.array([0.9, 0.8, 0.6, 0.2]), np.array([1, 0, 1, 0]))
    assert (scores["positives"], scores["negatives"]) == (2, 2)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == 1.0
    assert scores["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert scores["base_rate"] == 0.5


def test_binary_scores_without_both_outcomes_reports_counts_only():
    scores = binary_scores(np.array([0.9, 0.1]), np.array([1, 1]))
    assert scores["positives"] == 2
    assert scores["precision"] is None
    assert scores["average_precision"] is None
