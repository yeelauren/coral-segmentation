"""Which checkpoint artifact a spot restart downloads."""

from mermaidseg.logger import _latest_checkpoint_path


def test_latest_is_the_highest_epoch_ckpt():
    paths = ["checkpoints/model_epoch2.ckpt", "checkpoints/model_epoch10.ckpt"]
    assert _latest_checkpoint_path(paths) == "checkpoints/model_epoch10.ckpt"


def test_old_loop_checkpoint_does_not_outrank_newer_ckpt_files():
    """A run that began on the removed loop holds ``model_epoch40``; after a restart from
    epoch 0 its new ``.ckpt`` files must be the ones resumed from."""
    paths = [
        "checkpoints/model_epoch40",
        "checkpoints/model_epoch0.ckpt",
        "checkpoints/model_epoch25.ckpt",
    ]
    assert _latest_checkpoint_path(paths) == "checkpoints/model_epoch25.ckpt"


def test_without_any_ckpt_the_highest_epoch_is_returned():
    paths = ["checkpoints/model_epoch3", "checkpoints/model_epoch40"]
    assert _latest_checkpoint_path(paths) == "checkpoints/model_epoch40"
