"""Taxon and bleaching state of CoralNet labels that record both in one name.

A CoralNet label such as "Bleached Pocillopora" maps to the MERMAID attribute "Bleached coral",
which loses the genus. A label-state table gives each such label its taxon (which then rolls up
like any other label) and marks it bleached. Bleaching is a three-state attribute per point:

* bleached: the label is in the table with ``bleached`` true;
* not bleached: a coral point with another label, in a source that records bleaching for it
  (see :func:`tracked_not_bleached`);
* not tracked: everything else. These points give the bleached output no gradient.

"Not bleached" depends on the source as well as the label, so such points get their own source
label, the CoralNet id followed by :data:`NOT_BLEACHED_SUFFIX`. The class lookup treats it like
the plain id; the attribute lookup (:func:`bleached_lookup`) reads the state from it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch

NOT_BLEACHED_SUFFIX = "|nb"
CORAL_ROOTS = frozenset({"hard coral", "soft coral"})
STATE_COLUMNS = ("coralnet_id", "taxon", "bleached")

# Encoding shared with the morphology head: 0 = unknown, 1 = false, 2 = true.
UNKNOWN, FALSE, TRUE = 0, 1, 2


def load_label_states(path: str | Path) -> pd.DataFrame:
    """Read a label-state CSV: ``coralnet_id``, ``taxon`` (MERMAID name) and ``bleached``."""
    states = pd.read_csv(path)
    missing = [c for c in STATE_COLUMNS if c not in states.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    if states["coralnet_id"].duplicated().any():
        raise ValueError(f"{path} lists a coralnet_id more than once")
    states = states.assign(
        coralnet_id=states["coralnet_id"].astype(int),
        taxon=states["taxon"].str.strip().str.lower(),
        bleached=states["bleached"].astype(str).str.strip().str.lower().eq("true"),
    )
    return states[list(STATE_COLUMNS)]


def root_category(label: str | None, hierarchy: Mapping[str, str | None]) -> str | None:
    """The top ancestor of a lower-cased label, or ``None`` when it is not in ``hierarchy``."""
    if label is None or label not in hierarchy:
        return None
    seen: set[str] = set()
    while hierarchy.get(label) and label not in seen:
        seen.add(label)
        label = hierarchy[label]
    return label


def _genus(taxon: str) -> str:
    """First word of a taxon name: the genus of a genus or species, else the name's first word."""
    return taxon.split()[0]


def tracked_not_bleached(
    annotations: pd.DataFrame,
    taxon_by_id: Mapping[int, str | None],
    hierarchy: Mapping[str, str | None],
    states: pd.DataFrame,
) -> np.ndarray:
    """Mark the coral points that can be trusted as not bleached.

    A coral point with a label outside the bleached set counts as not bleached when its source
    has, anywhere in ``annotations``, a bleached label with no genus (taxon "hard coral" or
    "soft coral") or a bleached label of the point's own genus. A source that only ever labels
    bleached Pocillopora says nothing about its Porites.

    Args:
        annotations: ``source_id`` and ``coralnet_id`` per point; pass every point on disk, before
            any train/validation split, so both sides see the same sources.
        taxon_by_id: CoralNet id -> lower-cased MERMAID name, after the table's taxa are applied.
        hierarchy: Lower-cased label -> parent.
        states: Output of :func:`load_label_states`.

    Returns:
        Boolean array aligned with ``annotations``.
    """
    bleached_ids = set(states.loc[states["bleached"], "coralnet_id"])
    label_ids = annotations["coralnet_id"].astype(int)
    taxon = label_ids.map(taxon_by_id)
    roots = {t: root_category(t, hierarchy) for t in taxon.dropna().unique()}
    is_coral = taxon.map(roots).isin(CORAL_ROOTS).to_numpy()
    is_bleached = label_ids.isin(bleached_ids).to_numpy()
    genus = taxon.fillna("").map(lambda t: _genus(t) if t else "")
    sources = annotations["source_id"].astype(int)

    bleached = pd.DataFrame(
        {"source": sources[is_bleached], "taxon": taxon[is_bleached], "genus": genus[is_bleached]}
    )
    generic_sources = set(bleached.loc[bleached["taxon"].isin(CORAL_ROOTS), "source"])
    genus_pairs = set(zip(bleached["source"], bleached["genus"], strict=True))
    same_genus = np.fromiter(
        ((s, g) in genus_pairs for s, g in zip(sources, genus, strict=True)),
        dtype=bool,
        count=len(annotations),
    )
    return is_coral & ~is_bleached & (sources.isin(generic_sources).to_numpy() | same_genus)


def class_name_map(
    base: Mapping[str, str | None], states: pd.DataFrame, source_names: list[str]
) -> dict[str, str]:
    """Source label -> MERMAID name with the table's taxa applied and suffixed labels added.

    Args:
        base: CoralNet id (as text) -> MERMAID name, ``None`` for unmapped labels.
        states: Output of :func:`load_label_states`.
        source_names: Every source label of the datasets, including suffixed ones.
    """
    mapped = {k: v for k, v in base.items() if v is not None}
    mapped.update({str(i): t for i, t in zip(states["coralnet_id"], states["taxon"], strict=True)})
    for name in source_names:
        plain = name.removesuffix(NOT_BLEACHED_SUFFIX)
        if name != plain and plain in mapped:
            mapped[name] = mapped[plain]
    return mapped


def bleached_lookup(
    global_id2source: Mapping[int, tuple[str, str]], states: pd.DataFrame
) -> torch.Tensor:
    """``(N + 1, 1)`` bleached target per global source-label id: 0 unknown, 1 false, 2 true."""
    bleached_ids = {str(i) for i in states.loc[states["bleached"], "coralnet_id"]}
    table = np.full((max(global_id2source, default=0) + 1, 1), UNKNOWN, dtype=np.float32)
    for global_id, (_, name) in global_id2source.items():
        if name.endswith(NOT_BLEACHED_SUFFIX):
            table[global_id, 0] = FALSE
        elif name in bleached_ids:
            table[global_id, 0] = TRUE
    return torch.from_numpy(table)


def binary_scores(probability: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> dict:
    """Precision, recall, F1 and average precision of a yes/no output on known points.

    Args:
        probability: Predicted probability of "yes" per point.
        target: 1 for "yes", 0 for "no", same length.
    """
    target = target.astype(bool)
    positives, negatives = int(target.sum()), int((~target).sum())
    scores: dict[str, float | int | None] = {
        "positives": positives,
        "negatives": negatives,
        "precision": None,
        "recall": None,
        "f1": None,
        "average_precision": None,
        "base_rate": positives / max(len(target), 1),
    }
    if positives == 0 or negatives == 0:
        return scores
    predicted = probability >= threshold
    true_positive = int((predicted & target).sum())
    precision = true_positive / max(int(predicted.sum()), 1)
    recall = true_positive / positives
    order = np.argsort(-probability, kind="stable")
    hits = target[order]
    precision_at_k = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    scores.update(
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-12),
        average_precision=float(precision_at_k[hits].mean()),
    )
    return scores
