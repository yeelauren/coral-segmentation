# Split config schema

Schema for the MermaidSeg split YAML configs. Read it before editing or reviewing anything under `configs/`; the config reviewer agents and `/run-experiment-project` rely on it.

## Split Config Architecture

Experiments use **four YAML files**, merged by `setup_config()`:

| File | Top-level key | Required contents |
|------|---------------|-------------------|
| `data_config.yaml` | `data` | `default` + **every** registered dataset (splits may be `None`) |
| `training_config.yaml` | `training` | `training_mode`, `optimizer`, `class_subset`, `padding`, `batch_size` |
| `model_config.yaml` | `model` | `name`, `encoder_name`, `input_size` |
| `logger_config.yaml` | `logger` | `uri`, `experiment_name`, `system_metrics`, `system_metrics_sampling_interval`, `keep_last_n_checkpoints`, `save_full_state_dict` (`log_checkpoint` optional) |

Required fields are the pydantic models in `mermaidseg/config_schema.py`; the training, model and logger models use `extra="forbid"`, so a misspelled key is an error.

CBM variants: `training_config_cbm.yaml`, `model_config_cbm.yaml`.

`run_name` is NOT in YAML — set via `--run-name` CLI flag.

## data_config.yaml

```yaml
data:
  default:
    train:
      transform: { SmallestMaxSize: {...}, Normalize: {mean: [...], std: [...]} }
    val:
      transform: { Resize: {...}, Normalize: {...} }
  coralnet:
    train:
      whitelist_sources: [1645, 1783, ...]
    val:
      whitelist_sources: [1776, 2297, ...]
  mermaid:
    val: None   # skip this split
  # ... and every other registered dataset, e.g.
  catlin_seaview:
    train: None
    val: None
```

Rules:
- The data config must declare exactly the registered datasets: `pacific_labeled_corals`,
  `moorea_labeled_corals`, `catlin_seaview`, `mermaid`, `coralnet`, `coralscapes`,
  `coralscapes_v2`, `benthos_yuval`, `coralnet_local` (the offline local subset; keep it at
  `None` splits for S3 runs). Missing or unknown names fail `sm-validate`.
- `data.default` provides shared transforms merged into each dataset
- Per-dataset `train`/`val` may be `None` to skip that split
- Transforms use `transform:` key (compiled to albumentations by `preprocess_data_config`)
- Dataset filters are dataset-specific: `whitelist_sources` (coralnet), `whitelist_regions`
  (catlin_seaview), `whitelist_years` (moorea_labeled_corals), `whitelist_subsets` and
  `whitelist_sites` (pacific_labeled_corals; `whitelist_sites` also benthos_yuval), `split`
  (coralscapes)
- ImageNet Normalize in every active split is the convention (not enforced by code)

## training_config.yaml

Required under `training`:
- `training_mode`: `"standard"`, `"concept"` or `"concept-bottleneck"`
- `batch_size`, `class_subset`, `padding`
- `optimizer` with `type`, `lr`

Optional but set in every shipped config: `epochs`, `loss` (with `type`), `scheduler` (with
`type`; `total_iters` should match `epochs`), `label_roll_up`, `freeze_encoder`. Non-standard
modes require `concept_mapping_path`.

CBM additions:
- `concept_mapping_path`: path to `class_to_concepts.csv`
- `freeze_encoder`: boolean
- `loss.type`: `ConceptBottleneckLoss` with `lambda_weight`

## model_config.yaml

`model.name` must be one of:
- `LinearDINOv3`, `LinearLoRADINOv3`, `LinearDualDINOv3`, `LinearDualLoRADINOv3`,
  `LinearDPTDINOv3`, `LinearDPTLoRADINOv3`, `ConceptBottleneckDINOv3`,
  `ConceptBottleneckDPTDINOv3`, `ConceptBottleneckDPTLoRADINOv3`
  (resolved by `getattr(mermaidseg.model.models, name)` in `mermaidseg/model/meta.py`)

## Loss / Mode Pairing

- `standard` → `CrossEntropyLoss`, `ClassWeightedFocalLoss` or `TaxonomicalLoss` (with `ignore_index`)
- `standard` with a `LinearDual*` model → `DualTaxonomicalLoss`
- `concept-bottleneck` → `ConceptBottleneckLoss` (with `lambda_weight`, `ignore_index`)

## Deprecated Patterns — Flag If Seen

- Monolithic single-file configs with top-level `run_name` + `augmentation`
- `data.name`, `data.batch_size`, `data.concept_mapping_flag`
- Split CSV references (`run1_train_sources.csv`)
- Top-level `augmentation.train/val/test` section
- `training_mode: "segmentation"` (invalid; use `standard`). `"concept"` is still a valid mode.
