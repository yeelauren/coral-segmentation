"""Offline harness for running ``scripts/train.py`` end to end on CPU.

Replaces the S3-backed datasets with tiny synthetic ones and DINOv3 with a stub encoder, so
``main()`` runs the real Experiment -> Logger -> train/fit path without network access.
Used in-process by the dry-run tests and, through a wrapper script, by the SIGTERM test
(``python wrapper.py <train.py args>``), which needs a child process it can signal.

With ``HARNESS_STALL_FILE`` set, the first training batch writes that file and then sleeps,
so a test can wait for the file and know the child is inside ``fit()``.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
STALL_FILE_ENV = "HARNESS_STALL_FILE"
SIZE = 28  # a multiple of the stub encoder's patch size (14)

_NO_DATASETS = (
    "pacific_labeled_corals",
    "moorea_labeled_corals",
    "catlin_seaview",
    "coralnet",
    "coralscapes",
    "coralscapes_v2",
    "benthos_yuval",
    "coralnet_local",
)


class SyntheticDataset:
    """The dataset surface ``SourceLabelRegistry`` and the loaders use; two classes."""

    def __init__(self, name: str = "mermaid", num_samples: int = 8, **_ignored):
        self.SOURCE_NAME = name
        self.source_id2name = {0: "background", 1: "coral"}
        self.source_name2id = {"background": 0, "coral": 1}
        self.num_source_classes = 2
        self._num_samples = num_samples
        self._global_offset = 0

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int):
        gen = torch.Generator().manual_seed(idx)
        image = torch.randn(3, SIZE, SIZE, generator=gen)
        labels = torch.randint(0, 2, (SIZE, SIZE), generator=gen)
        return image, labels

    def set_global_offset(self, offset: int) -> None:
        self._global_offset = offset

    def num_load_failures(self) -> int:
        return 0


class _StubEncoder(torch.nn.Module):
    """Stands in for the DINOv3 ``AutoModel``: a trainable 1x1 conv per patch, so the
    linear head has something to learn from. Prefix tokens are zeros (5 = CLS + 4
    registers, as DINOv3)."""

    hidden_size = 64
    patch_size = 14
    n_prefix = 5

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=self.hidden_size, patch_size=self.patch_size)
        self.proj = torch.nn.Conv2d(3, self.hidden_size, self.patch_size, self.patch_size)

    def forward(self, pixel_values, **_):
        feats = self.proj(pixel_values).flatten(2).transpose(1, 2)
        prefix = feats.new_zeros(feats.shape[0], self.n_prefix, self.hidden_size)
        return SimpleNamespace(last_hidden_state=torch.cat([prefix, feats], dim=1))


def write_configs(directory: Path) -> list[str]:
    """Write tiny data, model and training configs into ``directory``; return the ``train.py`` flags
    that select them, plus the committed logger config."""
    data = {"data": {name: {"train": "None", "val": "None"} for name in _NO_DATASETS}}
    data["data"]["mermaid"] = {"train": {}, "val": {}}
    training = {
        "training": {
            "training_mode": "standard",
            "freeze_encoder": True,
            "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
            "epochs": 5,
            "optimizer": {"type": "AdamW", "lr": 0.001},
            "iterations_per_train_epoch": 2,
            "iterations_per_val_epoch": 1,
            "batch_size": 2,
            "padding": 3,
            "label_roll_up": False,
            "class_subset": ["coral"],
        }
    }
    model = {
        "model": {
            "name": "LinearDINOv3",
            "encoder_name": "facebook/dinov3-vits16-pretrain-lvd1689m",
            "input_size": [SIZE, SIZE],
        }
    }
    paths = {}
    for stem, doc in (("data", data), ("model", model), ("training", training)):
        paths[stem] = directory / f"{stem}_config.yaml"
        paths[stem].write_text(yaml.safe_dump(doc, sort_keys=False))
    return [
        "--config-data",
        str(paths["data"]),
        "--config-model",
        str(paths["model"]),
        "--config-training",
        str(paths["training"]),
        "--config-logger",
        str(REPO / "configs" / "logger_config.yaml"),
        "--run-name",
        "harness",
        "--experiment-name",
        "harness",
        "--device",
        "cpu",
    ]


def _stall_in_first_training_batch(stall_file: Path) -> contextlib.AbstractContextManager:
    from mermaidseg.model.lightning_module import SegmentationModule

    original = SegmentationModule.training_step

    def training_step(self, *args, **kwargs):
        stall_file.write_text("in first training batch")
        time.sleep(600)
        return original(self, *args, **kwargs)

    return patch.object(SegmentationModule, "training_step", training_step)


@contextlib.contextmanager
def offline_mocks():
    """Patch the dataset registry and the DINOv3 encoder; stall if ``STALL_FILE_ENV`` is set."""
    import mermaidseg.model.models as models_mod

    registry = {"mermaid": lambda **kw: SyntheticDataset("mermaid")}
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict("mermaidseg.experiment.DATASET_REGISTRY", registry))
        stack.enter_context(
            patch.object(
                models_mod,
                "AutoModel",
                SimpleNamespace(from_pretrained=lambda *a, **k: _StubEncoder()),
            )
        )
        stall_file = os.environ.get(STALL_FILE_ENV)
        if stall_file:
            stack.enter_context(_stall_in_first_training_batch(Path(stall_file)))
        yield


def main() -> None:
    """Run ``scripts/train.py``'s ``main()`` on the offline mocks, with ``sys.argv[1:]``."""
    sys.path.insert(0, str(REPO))
    from scripts.train import main as train_main

    with offline_mocks():
        train_main()


if __name__ == "__main__":
    main()
