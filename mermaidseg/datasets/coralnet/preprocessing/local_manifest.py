"""Build the annotation manifest for a folder of locally downloaded CoralNet images.

The output has one row per annotation point of every saved image, in the layout
``scripts/diagnostics/local_loss_compare_coralnet.py`` reads from the existing local subset
(``local_path``, ``row``, ``col``, ``mermaid_label``, ``growth_form_name``,
``is_coral_growth_form``), plus the columns the dataset analysis needs: the tier that selected
the image, the source's region, and each label's trained class, root category and flags.

Points whose CoralNet label has no MERMAID mapping are kept with a null ``mermaid_label``, as
they are in the existing subset manifest, so unmapped bleaching labels stay countable.

Two columns of the existing subset manifest are left out on purpose: ``is_top_priority`` and
``is_rare``. The script that derived them is not in the repository, so they cannot be
reproduced. ``is_rare_label`` here is this module's own, documented rule.
"""

from __future__ import annotations

from collections.abc import Iterable

import ibis
import pandas as pd
from ibis import _

from mermaidseg.datasets.coralnet.preprocessing.local_topup import IMAGE_KEYS

MANIFEST_COLUMNS = [
    "source_id",
    "image_id",
    "image_s3_key",
    "uses_resized_image",
    "row",
    "col",
    "coralnet_id",
    "mermaid_label",
    "growth_form_name",
    "is_coral_growth_form",
    "local_path",
    "tier",
    "region",
    "trained_class",
    "root_category",
    "is_hard_coral",
    "is_bleached",
    "is_rare_label",
]


def build_subset_manifest(
    manifest: ibis.Table,
    saved: pd.DataFrame,
    labels: pd.DataFrame,
    rare_labels: Iterable[str],
) -> pd.DataFrame:
    """Annotation rows of the saved images, with label and selection columns attached.

    Args:
        manifest: Training manifest rows with [source_id, image_id, row, col, coralnet_id,
            image_s3_key, uses_resized_image]. ``row``/``col`` are already scaled to the size
            the image is saved at.
        saved: One row per image on disk with [source_id, image_id, tier, region].
        labels: Output of ``local_topup.build_label_table``.
        rare_labels: MERMAID labels to flag as ``is_rare_label``
            (``local_topup.rare_mermaid_labels``).

    ``is_coral_growth_form`` is true when the label has a growth form and its root category is
    hard coral. ``local_path`` is relative to the folder that holds ``images/``.

    Raises:
        ValueError: if ``labels`` or ``saved`` repeat a key, or a saved image has no rows in
            ``manifest``.
    """
    if labels["coralnet_id"].duplicated().any():
        # A repeated id would multiply every annotation that carries it in the join below.
        raise ValueError("The label table has more than one row for a coralnet_id.")
    if saved.duplicated(IMAGE_KEYS).any():
        raise ValueError("The saved-image table lists an image more than once.")

    images = ibis.memtable(
        saved[[*IMAGE_KEYS, "tier", "region"]].astype(
            {"source_id": "int64", "image_id": "string", "tier": "string", "region": "string"}
        )
    )
    label_table = ibis.memtable(
        labels.assign(is_rare_label=labels["mermaid_label"].isin(set(rare_labels)))
    )

    rows = (
        manifest.mutate(
            source_id=_.source_id.cast("int64"), coralnet_id=_.coralnet_id.cast("int64")
        )
        .join(images, IMAGE_KEYS)
        .join(label_table, "coralnet_id", how="left")
        .select(
            source_id=_.source_id.cast("int32"),
            image_id=_.image_id,
            image_s3_key=_.image_s3_key,
            uses_resized_image=_.uses_resized_image,
            row=_.row,
            col=_.col,
            coralnet_id=_.coralnet_id.cast("string"),
            mermaid_label=_.mermaid_label,
            growth_form_name=_.growth_form,
            is_coral_growth_form=(
                _.growth_form.notnull() & _.is_hard_coral.fill_null(False)  # noqa: PD004
            ),
            local_path="images/s" + _.source_id.cast("string") + "/" + _.image_id + ".jpg",
            tier=_.tier,
            region=_.region,
            trained_class=_.trained_class,
            root_category=_.root_category,
            is_hard_coral=_.is_hard_coral.fill_null(False),
            is_bleached=_.is_bleached.fill_null(False),
            is_rare_label=_.is_rare_label.fill_null(False),
        )
        .order_by(["source_id", "image_id", "row", "col", "coralnet_id"])
    ).to_pandas()

    found = len(rows[IMAGE_KEYS].drop_duplicates())
    if found != len(saved):
        raise ValueError(
            f"{len(saved) - found} saved images have no annotation rows in the manifest."
        )
    return rows[MANIFEST_COLUMNS]
