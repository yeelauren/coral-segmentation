# CoralNet local subset (`coralnet_local`)

`CoralNetLocalDataset` reads a downloaded slice of the CoralNet training data from local
files, so the full `Experiment` path (datasets → registry → model → evaluator) can run with
no S3 access. Use it for offline smoke runs and to check notebooks and training changes
locally; it is not a substitute for the full CoralNet corpus.

## Layout

```
<root>/
  subset_manifest.parquet   # one row per point annotation
  benthic_hierarchy.json    # optional cached MERMAID hierarchy (name -> parent name)
  images/s<source_id>/<image_id>.jpg
```

Manifest columns read: `source_id`, `image_id`, `row`, `col`, `mermaid_label`, `local_path`
(relative to `<root>`). `row`/`col` are pixel coordinates in the stored image. Labels are
already MERMAID benthic-attribute names, so the registry maps them to targets by name
(identity), with no CoralNet API call. Points with no `mermaid_label` are skipped when the
masks are built (the base dataset logs how many); an image whose points are all unlabelled
stays in the dataset as an all-background sample.

## Splits

`holdout_role: train | val` holds out whole CoralNet sources covering about
`holdout_fraction` of images, chosen by `holdout_seed`, so one reef survey never lands in both
splits. Sources are taken in seeded order while they fit under the target, then at most one
more if it lands closer, so a single very large source is not pulled into validation. On the
current subset `holdout_fraction: 0.1` gives 9.9–10.1% of images across seeds. Annotation
counts per image vary by source, so the share of annotations can differ. Omit `holdout_role`
to use every image.

## Running offline

```bash
export MERMAIDSEG_CORALNET_LOCAL_DIR=/path/to/coralnet_local_subset   # default: data/coralnet_local_subset
export MERMAIDSEG_BENTHIC_HIERARCHY_PATH=$MERMAIDSEG_CORALNET_LOCAL_DIR/benthic_hierarchy.json
export HF_HUB_OFFLINE=1   # DINOv3 backbone must already be in the Hugging Face cache
uv run python -m mermaidseg.experiment dry-run configs/runs/local_coralnet_lora_r8.yaml
```

The same environment works for `scripts/diagnostics/profile_step.py
configs/runs/local_coralnet_lora_r8.yaml`, which profiles a few training steps offline.

`MERMAIDSEG_BENTHIC_HIERARCHY_PATH` makes `initialize_benthic_hierarchy` read the cached file
instead of the MERMAID API; label roll-up and the hierarchy metrics need it. The data config
is `configs/data_config_coralnet_local.yaml`; the training command and how to evaluate the
checkpoint are in the comments of `configs/runs/local_coralnet_lora_r8.yaml`.

Concept-bottleneck training is untested with this source: `configs/class_to_concepts.csv` has
no rows for `coralnet_local`. Standard-mode runs are what has been checked.
