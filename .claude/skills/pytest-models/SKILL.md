---
name: pytest-models
description: >-
  Write and run unit tests for MermaidSeg models, losses and checkpoints:
  shape contracts, gradient flow, frozen-encoder gating, save/load round trips
  and loss behaviour, all offline with a mocked DINOv3 encoder. Use when adding
  or changing a model in mermaidseg/model/models.py, a loss in loss.py, or
  checkpoint code, when a model test fails, or when asked "how do I test this
  model/loss without downloading DINOv3". For end-to-end pipeline wiring use
  /ml-pipeline-integration-tests.
---

# Model tests

Model tests live in `tests/model/` (for example `test_linear_dinov3_frozen.py`, `test_linear_lora.py`, `test_dual_head.py`, `test_loss_and_weights.py`, `test_checkpoint.py`). Shared fixtures are in `tests/conftest.py`. Read the closest existing test before writing a new one and copy its setup.

## Never download DINOv3 in a test

Models build their encoder with `AutoModel.from_pretrained` imported in `mermaidseg/model/models.py`. Replace it on that module with a tiny encoder that returns `5 + (H//p)·(W//p)` tokens (5 prefix tokens: CLS + 4 registers):

```python
from types import SimpleNamespace
import pytest
from unittest.mock import MagicMock
import torch
from mermaidseg.model import models as models_mod

class TinyEncoder(torch.nn.Module):
    def __init__(self, hidden_size=64, patch_size=16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, patch_size=patch_size)
        self.scale = torch.nn.Parameter(torch.ones(hidden_size))

    def forward(self, pixel_values, **_):
        b, _, h, w = pixel_values.shape
        seq = 5 + (h // self.config.patch_size) * (w // self.config.patch_size)
        return SimpleNamespace(last_hidden_state=torch.ones(b, seq, self.config.hidden_size) * self.scale)

@pytest.fixture
def model(monkeypatch):
    auto = MagicMock()
    auto.from_pretrained = lambda *a, **k: TinyEncoder()
    monkeypatch.setattr(models_mod, "AutoModel", auto)
    return models_mod.LinearDINOv3(num_classes=3, input_size=(32, 32))
```

For a full `MetaModel` (model + loss + optimizer from a config), use the `minimal_config` and `make_meta_model` fixtures from `tests/conftest.py` instead of building one by hand.

## What to test

**Shape contract.** `.logits` is `(B, num_classes, H, W)`, upsampled to the input size. CBM models return `ConceptBottleneckOutput` with `.concept_logits` and `.concept_outputs` (and `hidden_states` left `None`); dual-head models return `DualSegmenterOutput`.

```python
def test_logits_shape(model):
    out = model(torch.randn(2, 3, 32, 32))
    assert out.logits.shape == (2, 3, 32, 32)
```

**Prefix tokens dropped.** A change to token slicing should fail a test: patch features are `[:, 5:]`, never `[:, 1:]`. With the tiny encoder you can make prefix tokens distinctive and assert they don't reach the head.

**Gradient flow.** After `loss.backward()`, the head's parameters have non-zero gradients. For frozen models, the encoder gets **no** gradient even when its `requires_grad` is left on (see `test_linear_dinov3_frozen.py`). For LoRA models, only the adapter parameters train.

**Loss behaviour.** All losses return `(loss, components_dict)` and respect `ignore_index`. `CrossEntropyLoss`, `ClassWeightedFocalLoss` and `TaxonomicalLoss` take `(logits, targets)`; `ConceptBottleneckLoss` takes `(outputs, target_labels, concept_logits, target_concepts)` and `DualTaxonomicalLoss` takes `(outputs, target_labels, morphology_logits, morphology_targets)`. Test a hand-computed tiny case, a batch where every pixel is ignored (finite, no NaN), and class weights changing the result (`test_loss_and_weights.py`, `test_taxonomical_loss.py`).

**Checkpoint round trip.** Save with the project's checkpoint helpers, load into a fresh model, and compare `state_dict()` tensors. Cover frozen-parameter exclusion (`excludes_frozen_params`) and loading an older checkpoint layout (`test_checkpoint.py`, `test_meta_checkpoint_loading.py`).

**Eval mode.** `model.eval()` + `torch.no_grad()` gives deterministic outputs for the same input.

## Running

```bash
uv run --extra all --group tests pytest tests/model/ -v
uv run --extra all --group tests pytest tests/model/test_linear_lora.py -k shape -v
uv run --extra all --group tests pytest tests/model/ --cov=mermaidseg.model --cov-report=term-missing
```

CI (`.github/workflows/tests.yml`) runs everything except tests marked `slow`, `integration`, `live` or `mps`, so a plain model test runs on every PR. Mark Apple-silicon-only tests `@pytest.mark.mps`; `tests/conftest.py` skips them on machines without MPS. Mark it `@pytest.mark.slow` only if it genuinely takes seconds.
