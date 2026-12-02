---
name: explore-dataset-project
description: >-
  Explore what a MermaidSeg experiment will actually train on before (or
  after) a run: which datasets and splits a config loads, sample counts, class
  counts in the target label space, class imbalance, per-source/region
  breakdown, and concept coverage for CBM runs. Use when someone asks "how many
  images/annotations does this config use", "which classes are rare", "is this
  split balanced", "what does class_subset keep", or wants to compare the data
  behind two run YAMLs. Reads the real datasets through Experiment, or the
  dataset_stats CSVs a past run logged to MLflow.
---

# Explore a dataset config

See what a run will train on without running training. Everything here goes through the same code `scripts/train.py` uses, so the numbers match what the model sees.

## Option A: a past run (no S3 needed)

Every training run logs dataset statistics to MLflow under `dataset_stats/` (`Logger.log_dataset_statistics`):

| Artifact | What it holds |
|---|---|
| `class_counts.csv` | per-class × split counts in target (model) label space |
| `source_stats.csv` | per region/source × split image and annotation counts |
| `class_by_source.csv` | source × class × split, for spotting drift between sources |
| `train_summary.yaml` | top-K class shares, effective number of classes, density distribution |

If a similar run already exists, download these from the run in MLflow first. It's much faster than rebuilding the datasets.

## Option B: build the datasets from a run YAML

This needs S3 and Hugging Face access (same as `python -m mermaidseg.experiment dry-run`), and the run's data config must declare every registered dataset (unused ones with `None` splits). Run it in a notebook or `uv run --extra training python`:

```python
from mermaidseg.experiment import Experiment
from mermaidseg.dataset_reconciliation.dataset_stats import (
    resolve_split_annotations, compute_class_counts, compute_source_stats,
    compute_class_by_source, compute_train_summary,
)

exp = Experiment.from_run_yaml("sagemaker/configs/baseline/run.yaml")
exp.datasets()                      # prints "<dataset> - <split>: <n> samples" for each
registry = exp.registry             # source labels -> target classes
train_loader, val_loader = exp.dataloaders()

resolved = {}
for name, loader in {"train": train_loader, "val": val_loader}.items():
    r = resolve_split_annotations(loader.dataset, registry)
    if r is not None:
        resolved[name] = r

class_counts = compute_class_counts(resolved, registry)          # DataFrame
source_stats = compute_source_stats(resolved)                    # DataFrame
class_by_source = compute_class_by_source(resolved, registry)    # DataFrame
summary = compute_train_summary(resolved, registry)              # dict
```

`nbs/datasets/Dataset_Exploration.ipynb` is the interactive version.

## What to look at

- **Sample counts per dataset and split.** A dataset showing 0 samples, or missing entirely, usually means a whitelist filter (`whitelist_sources`, `whitelist_regions`, …) matched nothing, or the split is `None` in the data config.
- **Imbalance.** Sort `class_counts` by train count. Report the ratio between the most and least common kept classes and any class with only a handful of annotations. This is why runs select on `miou`, not accuracy.
- **`class_subset` effects.** `training.class_subset` is passed to the registry as `target_label_subset`, so only those target classes get their own output; check `class_counts` to see where everything else ended up. `make sm-validate` flags subset names that aren't in the committed label mapping. Compare against `/coral-benthic-taxonomy`'s segmentation class list when a class looks missing.
- **Source drift.** `class_by_source` shows a class that only appears in one source or region. A model can learn the source rather than the class.
- **Padding.** `training.padding` (pixels around each point annotation) changes how many pixels each annotation labels. Note it alongside the counts.
- **CBM runs.** Check every kept class has a row in `training.concept_mapping_path` (`configs/class_to_concepts.csv`). A class with no concepts is silently dropped from concept supervision.

## Reporting

Give the user a short table (dataset × split × images × annotations), the top and bottom classes by count with the imbalance ratio, and anything that looks wrong (empty splits, classes present in val but not train, single-source classes). Say which option you used (MLflow artifacts or rebuilt datasets) so they know how fresh the numbers are.
