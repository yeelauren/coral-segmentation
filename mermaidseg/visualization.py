import colorsys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def get_legend_elements(
    annotations: pd.DataFrame, include_growth_form: bool = False
) -> list | tuple[list, list]:
    """Generate matplotlib legend elements for benthic attributes and optionally growth
    forms.

    Args:
        annotations (pd.DataFrame): Must contain 'benthic_attribute_name' and 'benthic_color'.
            If `include_growth_form` is True, must also contain 'growth_form_name' and
            'growth_form_marker'.
        include_growth_form (bool, optional): Whether to include growth form legend elements.
            Defaults to False.
    Returns:
        list | tuple[list, list]: If `include_growth_form` is False, a list of Line2D legend
            elements for benthic attributes. If True, a tuple
            ``(benthic_legend_elements, growth_legend_elements)``.
    """
    unique_benthic = annotations[["benthic_attribute_name", "benthic_color"]].drop_duplicates()
    benthic_legend_elements = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color,
            label=name,
            markersize=10,
        )
        for name, color in zip(
            unique_benthic["benthic_attribute_name"], unique_benthic["benthic_color"], strict=False
        )
    ]
    if not include_growth_form:
        return benthic_legend_elements

    unique_growth = (
        annotations[["growth_form_name", "growth_form_marker"]].astype(str).drop_duplicates()
    )

    growth_legend_elements = [
        plt.Line2D(
            [0],
            [0],
            marker=marker,
            color="#4c72b0",
            label=name,
            markersize=10,
            linestyle="None",
        )
        for name, marker in zip(
            unique_growth["growth_form_name"], unique_growth["growth_form_marker"], strict=False
        )
    ]

    return benthic_legend_elements, growth_legend_elements


def denormalize_image(
    image: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    """Reverse ImageNet normalisation and return a uint8 image.

    Args:
        image (np.ndarray): Normalised image with shape (C, H, W).
        mean (np.ndarray | None): Per-channel mean used during normalisation.
            Defaults to ImageNet mean ``[0.485, 0.456, 0.406]``.
        std (np.ndarray | None): Per-channel std used during normalisation.
            Defaults to ImageNet std ``[0.229, 0.224, 0.225]``.
    Returns:
        np.ndarray: Denormalised image with shape (C, H, W), dtype uint8, values in [0, 255].
    """
    if mean is None:
        mean = np.array([0.485, 0.456, 0.406])
    if std is None:
        std = np.array([0.229, 0.224, 0.225])

    unnormalized_image = (image * std[:, None, None]) + mean[:, None, None]
    return (unnormalized_image * 255).astype(np.uint8)


# Colour palettes for segmentation maps. demo/rendering.py has similar helpers, but the deployed
# Space pins an old mermaidseg commit, so the demo keeps its own copies.

# Root categories of the MERMAID benthic tree (lower-case), in colour-blind-safe colours
# (Okabe-Ito based). CCA is kept away from the coral reds; substrate shares a grey family.
CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    "hard coral": (213, 94, 0),  # vermillion
    "soft coral": (204, 121, 167),  # reddish purple
    "macroalgae": (0, 158, 115),  # bluish green
    "turf algae": (150, 130, 40),  # olive brown (distinct from CCA yellow)
    "crustose coralline algae": (240, 228, 66),  # yellow
    "cyanobacteria": (86, 180, 233),  # sky blue
    "seagrass": (17, 119, 51),  # dark green
    "other invertebrates": (0, 114, 178),  # blue
    "sand": (232, 216, 168),  # tan
    "bare substrate": (140, 140, 140),  # grey
    "rubble": (185, 185, 185),  # light grey
}
UNKNOWN_CATEGORY_COLOR = (255, 0, 255)  # magenta: a root missing from CATEGORY_COLORS


def hsv_ramp(
    n: int,
    hue_deg_range: tuple[float, float],
    s_range: tuple[float, float] = (0.55, 0.9),
    v_range: tuple[float, float] = (0.55, 0.95),
) -> np.ndarray:
    """``n`` RGB colours with hues spread over ``hue_deg_range``, shape ``(n, 3)``
    uint8."""
    out = np.zeros((n, 3), dtype=np.uint8)
    h0, h1 = hue_deg_range
    for i in range(n):
        t = i / max(n - 1, 1)
        hue = ((h0 + (h1 - h0) * t) % 360) / 360.0
        sat = s_range[0] + (s_range[1] - s_range[0]) * (0.5 + 0.5 * np.sin(i * 1.7))
        val = v_range[0] + (v_range[1] - v_range[0]) * (0.5 + 0.5 * np.cos(i * 2.3))
        out[i] = [round(c * 255) for c in colorsys.hsv_to_rgb(hue, float(sat), float(val))]
    return out


def blend(image: np.ndarray, colors: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Alpha-blend per-pixel ``colors`` over an RGB ``image`` (both ``(H, W, 3)``
    uint8)."""
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 2:
        a = a[..., None]
    out = image.astype(np.float32) * (1.0 - a) + colors.astype(np.float32) * a
    return out.astype(np.uint8)


def category_palette(paths: dict[int, list[str]], num_classes: int) -> np.ndarray:
    """Per-class RGB coloured by root category; ``paths`` are root-to-leaf class
    paths."""
    palette = np.zeros((num_classes, 3), dtype=np.uint8)
    for i, path in paths.items():
        palette[i] = CATEGORY_COLORS.get(path[0], UNKNOWN_CATEGORY_COLOR)
    return palette


def class_palette(paths: dict[int, list[str]], num_classes: int) -> np.ndarray:
    """Per-class RGB: hard coral by family (hue) and genus (lightness), others by
    category.

    Families get evenly spaced hues around the wheel so the ~19 coral families stay
    apart; classes in a family vary in brightness. Non-coral classes keep their category
    hue with small brightness steps, so the category view and class view read
    consistently.
    """
    palette = category_palette(paths, num_classes).astype(np.float32)
    coral = {i: p for i, p in paths.items() if p[0] == "hard coral"}
    families = sorted({p[1] if len(p) > 1 else p[0] for p in coral.values()})
    hues = {f: 360.0 * k / max(len(families), 1) for k, f in enumerate(families)}
    by_family: dict[str, list[int]] = {}
    for i, p in sorted(coral.items()):
        by_family.setdefault(p[1] if len(p) > 1 else p[0], []).append(i)
    for family, ids in by_family.items():
        for k, i in enumerate(ids):
            val = 0.95 - 0.45 * k / max(len(ids) - 1, 1) if len(ids) > 1 else 0.85
            palette[i] = [c * 255 for c in colorsys.hsv_to_rgb(hues[family] / 360, 0.8, val)]
    by_category: dict[str, list[int]] = {}
    for i, p in sorted(paths.items()):
        if p[0] != "hard coral":
            by_category.setdefault(p[0], []).append(i)
    for ids in by_category.values():
        for k, i in enumerate(ids):
            palette[i] *= 1.0 - 0.35 * k / max(len(ids), 1)
    return palette.clip(0, 255).astype(np.uint8)
