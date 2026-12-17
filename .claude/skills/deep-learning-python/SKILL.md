---
name: deep-learning-python
description: >-
  MermaidSeg-specific PyTorch reference: model output contracts
  (SemanticSegmenterOutput, ConceptBottleneckOutput, DualSegmenterOutput), how
  the DINOv3 encoder is loaded and sliced, the project's losses, checkpoint
  save/load/resume helpers, and DataLoader performance with S3-backed datasets.
  Use when writing or modifying model, loss or training-loop code in mermaidseg/,
  or when a shape, checkpoint-loading or data-loading-speed question comes up.
---

# Deep Learning Python Patterns

Concrete PyTorch patterns specific to mermaid-segmentation.

## Model Output Contracts

**Logits are channels-first `[B, num_classes, H, W]` (NCHW), upsampled to the input
resolution, and returned inside a `SemanticSegmenterOutput` (`.logits`).** This matches
`torch.nn.CrossEntropyLoss` and the training loop's `argmax(dim=1)` directly — there is
**no** trailing-channel `[B, H, W, C]` form and **no** `permute` before the loss. (CBM
models return `ConceptBottleneckOutput` with `.logits`, `.concept_logits`, and
`.concept_outputs`, all NCHW.)

```python
class LinearDINOv3(nn.Module):
    def forward(self, x, labels=None, **kwargs) -> SemanticSegmenterOutput:
        # x: [B, 3, H, W]
        outputs = self.encoder(x, **kwargs)              # HF AutoModel
        patch_embeddings = outputs.last_hidden_state[:, 5:, :]  # skip CLS + 4 register tokens
        logits = self.head(patch_embeddings)             # [B, num_classes, th, tw]
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return SemanticSegmenterOutput(loss=None, logits=logits)  # [B, num_classes, H, W]
```

Always test shapes (channels-first, upsampled to input HxW):

```python
def test_forward_shape():
    model = LinearDINOv3(num_classes=128, input_size=(224, 224))
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.logits.shape == (2, 128, 224, 224), f"Got {out.logits.shape}"
```

## DINOv3 Backbone Integration

The encoder is a Hugging Face model loaded with `AutoModel.from_pretrained(encoder_name)` inside
`mermaidseg/model/models.py` (configs use `facebook/dinov3-vitb16-pretrain-lvd1689m` and
`facebook/dinov3-vitl16-pretrain-lvd1689m`; gated, so `HF_TOKEN` must be set). Don't load DINOv3 any
other way; tests mock `mermaidseg.model.models.AutoModel`.

```python
outputs = self.encoder(pixel_values)                  # [B, 3, H, W] in
tokens = outputs.last_hidden_state                    # [B, 5 + (H//16)*(W//16), hidden]
patch = tokens[:, 5:, :]                              # drop CLS + 4 register tokens
grid = patch.reshape(B, H // 16, W // 16, hidden).permute(0, 3, 1, 2).contiguous()  # [B, hidden, H/16, W/16]
```

The `.contiguous()` matters: the slice is strided, and MPS `conv2d` rejects or miscomputes
non-contiguous input (pytorch#169342). The heads in `models.py` do this.

- Patch size comes from `self.encoder.config.patch_size` (16 for these encoders), and the token grid
  from `input_size // patch_size`. Don't hard-code 14 (that was DINOv2).
- Once frozen (`freeze_encoder: true`, which every shipped standard config sets), `LinearDINOv3` runs the
  encoder under `torch.no_grad()` so no activations are kept (`ConceptBottleneckDINOv3` does not);
  LoRA variants (`use_lora=True`) wrap the encoder with PEFT adapters and train only those.
- DPT variants (`LinearDPTDINOv3`, `ConceptBottleneckDPT*`) read several intermediate layers rather
  than only the last one.

## Loss Functions for Imbalanced Data

The project already implements these in `mermaidseg/model/loss.py`, selected by `training.loss.type`:
`CrossEntropyLoss`, `BCEWithLogitsLoss`, `ClassWeightedFocalLoss` (class weights from `weight` / `weight_path`),
`TaxonomicalLoss`, `DualTaxonomicalLoss` and `ConceptBottleneckLoss`. All respect `ignore_index`
(default 0, background). Prefer configuring one of these over writing a new loss; the snippets below
explain the ideas.

**Cross-entropy with per-class weights:**

```python
class_counts = torch.tensor([1000, 100, 50, 10])  # imbalanced
weights = 1 / class_counts.float()
weights /= weights.sum()  # normalize

criterion = nn.CrossEntropyLoss(weight=weights, reduction='mean')
logits = model(x).logits  # [B, C, H, W] — already channels-first, no permute needed
loss = criterion(logits, labels)  # labels: [B, H, W]
```

**Focal loss for hard negatives:**

```python
# Implement focal loss: FL(pt) = -alpha * (1-pt)^gamma * log(pt)
def focal_loss(logits, labels, alpha=0.25, gamma=2.0):
    ce = F.cross_entropy(logits, labels, reduction='none')
    pt = torch.exp(-ce)
    focal = alpha * (1 - pt) ** gamma * ce
    return focal.mean()
```

## Gradient Flow Testing

Before training, verify gradients propagate:

```python
def test_gradient_flow():
    model = LinearDINOv3(num_classes=128, input_size=(224, 224))
    x = torch.randn(2, 3, 224, 224, requires_grad=True)
    labels = torch.randint(0, 128, (2, 224, 224))

    logits = model(x).logits  # [B, C, H, W] — feed CE directly, no permute
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    # Trainable head gets grads; a frozen backbone must NOT (verify, don't assume).
    assert model.head.classifier.weight.grad is not None
    for p in model.encoder.parameters():
        if not p.requires_grad:
            assert p.grad is None
    print("✓ Gradients flow to the head; frozen backbone stays frozen")
```

## Save/Load Checkpoints

Use the project helpers rather than hand-rolled dicts:

- **Save (training):** `fit()` (`mermaidseg/model/fit.py`) adds `CheckpointExport`
  (`mermaidseg/model/checkpoint_export.py`), which writes a Lightning
  `model_epoch<N>.ckpt` on a new best epoch or every `log_checkpoint` epochs. It holds Lightning's
  resume state (`state_dict`, optimizer, callbacks, loops) plus what
  `SegmentationModule.on_save_checkpoint` adds: `batches_seen`, `scheduler_state`, `warmup_state`,
  `best_monitor` and `excludes_frozen_params` (frozen parameters are left out by default). With a
  `Logger`, the file is uploaded to MLflow `checkpoints/`, and a best epoch also gets a lean
  `best-model/model.pt` (`config`, `model_state_dict`, `epoch`, `timestamp`, `metrics`,
  `excludes_frozen_params`).
- **Save (by hand):** `Logger.save_model_checkpoint(meta_model, epoch, metrics)` without
  `full_checkpoint_path` writes a plain dict: `config`, `model_state_dict`, `optimizer_state_dict`,
  `scheduler_state_dict`, `warmup_state`, `epoch`, `timestamp`, `metrics` and
  `excludes_frozen_params`. `fit()` does not use this form.
- **Load weights:** `mermaidseg.model.checkpoint.load_into(model, checkpoint)` takes
  `best-model/model.pt`, a plain-dict checkpoint or a training `.ckpt` (it reads the `model.` entries
  of the Lightning `state_dict`), and handles the frozen-parameter exclusion and older layouts. `MetaModel` calls it for `--model-checkpoint`.
- **Resume:** `fit(..., ckpt_path=<file>.ckpt)` resumes from a `.ckpt` that `CheckpointExport` wrote:
  weights, optimizer, schedulers, LR-warmup progress, early-stopping patience and the epoch count
  carry on. `scripts/train.py` does this automatically after a spot interruption (`_resume_ckpt`).
  A checkpoint in the plain-dict form above can't be resumed by `fit()`; `scripts/train.py` logs a
  warning and starts from epoch 0. `mermaidseg.model.checkpoint.restore_training_state` still
  exists for the plain-dict form, but nothing in the training path calls it.

A plain `model.load_state_dict(ckpt["model_state_dict"])` fails or silently misses weights when
frozen parameters were excluded, which is why `load_into` exists.

## Learning Rate Scheduling

Schedulers come from the training config, not code: the project's configs use `AdamW` with
`PolynomialLR` (`training.scheduler.type`), and `total_iters` should match `training.epochs`.
`MetaModel` clips gradients with `max_grad_norm`. LR warmup is `training.scheduler.warmup_iters`
(iterations; default 2000 if unset): the configs use 0 for frozen linear probes, 200 for LoRA and
2000 in `training_config.yaml` / `training_config_cbm.yaml`. To try a different schedule, change the
training config and fork the run rather than editing the training loop.

## Mixed precision

`training.mixed_precision: true` plus `mixed_precision_dtype` (the LoRA configs use `bfloat16`).
Autocast runs on CUDA and MPS only (`_resolve_amp` in `mermaidseg/model/meta.py`): MPS always uses
bf16, CUDA turns AMP off if the GPU lacks bf16 support, and CPU runs fp32. A `GradScaler` is used only
for fp16. The concept-bottleneck DPT tail runs with autocast disabled.

## DataLoader Performance for S3-Backed Datasets

Training reads ~38K images per epoch from S3. Three things prevent progressive slowdown:

**1. S3 client config** — `BaseCoralDataset.s3` is a lazy, per-process property that builds the
client with `s3_training_config()` (`mermaidseg/datasets/utils.py`). Subclasses use `self.s3` and
don't create clients in `__init__`: a boto3 client isn't picklable or fork-safe.

**2. Fork-safe workers** — `worker_init_fn` in `base_dataset.py` reinitializes S3 clients
per forked worker. Without this, `persistent_workers=True` causes inherited connection pools
to degrade over epochs (stale TCP, cross-process socket contention).

**3. Disk cache (opt-in, off on SageMaker)** — setting `MERMAIDSEG_IMAGE_CACHE_DIR` caches images on local
disk so epochs after the first read from disk. It has **no eviction bound**: on SageMaker the full corpus
filled `/opt/ml/tmp` within ~3 epochs and crashed the job when the checkpoint save hit `No space left on
device`, so `scripts/sagemaker_train_entrypoint.py` deliberately leaves it off. Use it only locally with
plenty of disk:
```python
os.environ["MERMAIDSEG_IMAGE_CACHE_DIR"] = str(Path.home() / ".cache" / "mermaidseg")
```

**4. DataLoader timeout** — `experiment.py` sets a DataLoader `timeout` when `num_workers > 0`
(default 300 s, override with `MERMAIDSEG_DATALOADER_TIMEOUT_SECONDS`, which must be > 0; `0` raises) so a stalled
S3 response fails instead of blocking a worker indefinitely.

**Diagnostic metrics** (measured per epoch by `EpochTiming` and logged by `EpochReporter`, both in
`mermaidseg/model/callbacks.py`):
- `train/data_loading_pct` — data loading as % of wall time (should stay stable across epochs)
- `train/samples_per_sec` — throughput (should not degrade)
- `train/time_taken` — epoch wall time

If `data_loading_pct` rises across epochs, check: S3 client config, worker init, cache.

## Common Pitfalls

| Pitfall | Fix |
|---------|-----|
| NaN loss | (a) Lower learning rate, (b) check for uninitialized weights, (c) reduce label smoothing, (d) verify loss weights sum to 1 |
| Frozen backbone updates | Always set `param.requires_grad = False` after loading; check after resume |
| Shape mismatches | Print intermediate shapes: `print(x.shape)` before/after each layer |
| GPU OOM | Reduce `batch_size`, freeze the encoder or use a LoRA variant, or a larger instance. Host-RAM OOM on SageMaker is a different problem: see `wiki/SageMaker-Jobs.md` |
| Slow training | Check `train/data_loading_pct` metric — if it rises across epochs, see DataLoader Performance section above |
| Progressive epoch slowdown | Fork-unsafe S3 clients. Use `s3_training_config()` and verify `worker_init_fn` reinits S3; only enable the disk cache locally (see above) |
