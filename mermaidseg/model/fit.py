"""Lightning-based training entry points."""

from __future__ import annotations

from typing import Literal

import torch

from mermaidseg.model.meta import _resolve_amp, _resolve_amp_dtype

TrainerPrecision = Literal["bf16-mixed", "16-mixed", "32-true"]


def trainer_precision(
    device: torch.device, mixed_precision: bool, mixed_precision_dtype: str | None
) -> TrainerPrecision:
    """Map the device and AMP config to a Lightning ``precision`` string.

    Reuses ``meta._resolve_amp`` so the rules match ``MetaModel``: autocast only on CUDA and
    MPS, MPS always bf16, and CUDA falls back to fp32 when bf16 is unsupported.
    """
    use_amp, dtype = _resolve_amp(
        device.type, bool(mixed_precision), _resolve_amp_dtype(mixed_precision_dtype)
    )
    if not use_amp:
        return "32-true"
    return "bf16-mixed" if dtype == torch.bfloat16 else "16-mixed"
