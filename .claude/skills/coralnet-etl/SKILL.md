---
name: coralnet-etl
description: "Use whenever working with CoralNet ETL data and its parquet outputs — running or debugging the pipeline (audit S3 sources, build annotations/images parquets, remediate incomplete sources, diagnose missing/failed files including resize-checkpoint gaps), OR reading those outputs on S3 to answer questions about a source: image counts (files in S3 vs images on CoralNet), which sources have truncated image_lists, audit/reconciliation columns, or which AWS profile and S3 path to use for the audit / annotations / images / reconciliation parquets. Trigger for prompts like \"how many images does source 295 have\", \"read the coralnet audit parquet\", \"AccessDenied reading etl-outputs/coralnet on s3\", \"why are images missing from the resize checkpoint\", or \"what columns are in the reconciliation report\". Do NOT use for the live scraper itself — running/tuning coralnet-refresh, browse-page timeouts, or worker/concurrency counts belong to the /coralnet-scraping skill."
---

# CoralNet ETL & Remediation

Console scripts defined in `pyproject.toml` `[project.scripts]`: `coralnet-etl`,
`coralnet-remediate` and `coralnet-resize` (covered here) and `coralnet-refresh`
(see `/coralnet-scraping`). All read/write S3 parquet. **Run everything through `uv run`.**

For anything about *scraping CoralNet itself* — the `coralnet-refresh` image_list
job, browse-page timeouts, how many shard workers to launch, or how the site
responds to image size and load — see the **`/coralnet-scraping`** skill. This
skill is about the offline parquet pipeline that consumes what the scraper writes.

## Pipeline order

```
audit ──> build-annotations ──> build-images        (coralnet-etl)
  │                                                   ↑
  └─> probe ──> redownload ──┘  (coralnet-remediate, when sources are incomplete)
```

## Reading the ETL parquets on S3 (profile, paths, columns)

When you just need to *read* an existing output (answer "how many images does
source X have", build a report, sanity-check a run), don't re-run the pipeline —
read the parquet directly.

**Use the `mermaid-core` AWS profile.** The `wcs-launcher` role (used to launch
SageMaker jobs) lacks `s3:ListBucket` on the sources bucket, so `aws s3 ls`/reads
fail with `AccessDenied`. `mermaid-core` is the SSO role with read access:

```bash
V=20260619_nogit   # a run version (see below)
B=s3://dev-datamermaid-sm-sources/etl-outputs/coralnet/$V
aws s3 cp $B/coralnet_audit_$V.parquet /tmp/a.parquet --profile mermaid-core
uv run python -c "import pandas as pd; print(pd.read_parquet('/tmp/a.parquet').shape)"
```

**Path layout.** All outputs live under
`s3://dev-datamermaid-sm-sources/etl-outputs/coralnet/<VERSION>/`, where
`<VERSION>` is `<YYYYMMDD>_<gitsha>` (e.g. `20260526_807b611`) or `<YYYYMMDD>_nogit`
when no git sha is available. Each run writes a self-contained version dir, so
`aws s3 ls .../etl-outputs/coralnet/ --profile mermaid-core` lists the runs.

**What's in each parquet (one row per…):**

| File (in `<VERSION>/`) | Grain | Key columns |
|---|---|---|
| `coralnet_audit_<V>.parquet` | source | `source_id`, `n_images_s3` (image **files** in S3), `n_images_csv` (rows in `image_list.csv` — the truncation-prone join key), `n_annotations` (annotation points), `n_unique_images_annotated` (distinct images in annotations ≈ **true CoralNet image count**), `n_labels`, `has_*` flags, `is_complete`, `image_count_match`, `image_list_covers_annotations` (#130 gate: `n_images_csv >= n_unique_images_annotated`), `*_csv_read_failed`, `errors` |
| `coralnet_annotations_<V>.parquet` | annotation point | `source_id`, `image_id`, `row`, `col`, `coralnet_id`, `status` |
| `coralnet_images_<V>.parquet` | image | `source_id`, `image_id`, `s3_key`, `width`, `height`, `longest_edge`, `file_size`, `needs_resize`, `header_status`, `error_message` |
| `reconciliation_report.parquet` (from `coralnet-remediate probe`; defaults next to `--audit-parquet`) | source | all audit cols **plus** `total_images_website` (CoralNet site "Total images"), `n_confirmed_website`, `n_unconfirmed_website`, `n_unclassified_website`, `source_url`, `images_gap` (= `total_images_website − n_images_s3`; null when the probe couldn't reach the source), `probe_accessible`, `probe_error`, `action` |
| `resize_manifest_<V>.parquet` | image | written by `scripts/coralnet/build_resize_manifest.py` (not by `build-images`) |
| `resize_checkpoint_<V>.parquet` | image | the `coralnet-resize` job's working checkpoint (`--push-checkpoint`) |
| `coralnet_training_manifest_<V>.parquet` | annotation | training manifest from `scripts/coralnet/build_coralnet_training_manifest.py` (per-row `image_s3_key`: resized copy when needed); the older `coralnet_training_resized_<V>` name is obsolete |

**Which count is which** (a recurring confusion):
- **Images in S3** → `n_images_s3` (audit).
- **Images on CoralNet** → `n_unique_images_annotated` (audit, derivable offline) or,
  if you ran a probe, `total_images_website` (reconciliation report). **The audit
  parquet has NO website-total column** — only the reconciliation report does.
- **Rows in the join list** (`image_list.csv`) → `n_images_csv`; when this is far
  below `n_unique_images_annotated`, that's the #130 truncation.

### Caveats: stale reads after a refresh/remediation

The audit (and any report built from it) is a **point-in-time snapshot** — every
row carries an `audit_timestamp`. If a source was changed *after* that timestamp,
the audit is stale for it. This bites in two common ways:

- **After a `coralnet-refresh`**, the source's `image_list.csv` is rewritten, so
  the audit's `n_images_csv` (and the derived `image_list_covers_annotations` /
  `is_complete` flags) reflect the *old, pre-refresh* state. A source can show
  `n_images_csv = 600` / `covers = False` in the audit yet have a full
  30,600-row list on S3 now. **Don't report audit `n_images_csv` for a recently
  refreshed source** — use the refresh job's new row count (`new=` on each source's log line, `new_rows` in the end-of-run summary), or read
  the live `s3://…/s<id>/image_list.csv` row count, or re-run the audit.
- **After a `coralnet-remediate redownload`**, `n_images_s3` is likewise stale —
  re-audit before trusting the file count.

Quick rule: counts you can derive purely from the annotation export
(`n_annotations`, `n_unique_images_annotated`, `n_labels`) are stable; counts that
depend on the S3 contents (`n_images_s3`, `n_images_csv`) go stale the moment a
refresh/redownload runs. When in doubt, compare `audit_timestamp` against the
relevant job's run time, and re-audit the touched sources (`coralnet-etl audit
--source-ids …`) rather than trusting the old parquet.

## coralnet-etl

`uv run coralnet-etl <command>` — subcommands:

| Command | What it does | Key flags |
|---------|--------------|-----------|
| `audit` | Walk `s3://<bucket>/<prefix>/s<N>/` per source, emit audit parquet | `--limit-sources`, `--source-ids`, `--source-ids-file` |
| `build-annotations` | Merge per-source CSVs into one parquet | `--audit <audit.parquet>` (required) |
| `build-images` | Build the image-metadata parquet (`coralnet_images_<V>.parquet` only) | `--annotations <annotations.parquet>` (required), `--resize-threshold`, `--checkpoint-every` (default 50000), `--limit-images` |
| `all` | audit → build-annotations → build-images in sequence | the above combined |

Common flags (all subcommands): `--bucket`, `--prefix`, `--output-dir` (default `outputs/coralnet-etl`),
`--workers` (default 16; `all` uses at least 32 for `build-images`), `--upload-to-s3` (without it
nothing is written to S3), `--version-tag`, `-v/--verbose`. Run `uv run coralnet-etl <cmd> --help` for the full
list — don't guess.

**`image_list.csv` is the join key.** The annotations × image_list join maps each
annotation `Name` to CoralNet's numeric `image_id` (how files are keyed in S3). A
truncated `image_list.csv` silently drops every uncovered annotated image — the
issue #130 bug. The audit's `image_list_covers_annotations` gate flags this; the
fix is run by the `coralnet-refresh` task (see `/coralnet-scraping`).

## coralnet-remediate

`uv run coralnet-remediate <command>` — for sources the audit flagged incomplete:

| Command | What it does | Required | Key optional flags |
|---------|--------------|----------|--------------------|
| `probe` | Hit CoralNet website per source; write reconciliation parquet | `--audit-parquet` | `--incomplete-parquet`, `--report-out`, `--delay-seconds` |
| `redownload` | Apply redownloads for actionable rows (full / csv-only / images-only) | `--report` | `--bucket`, `--prefix`, `--clean-prefix`, `--dry-run`, `--scraper-workers` |
| `all` | probe then redownload in sequence | `--audit-parquet` | all of the above |

**`probe` takes TWO parquets with different roles:**
- `--audit-parquet` (required): the *full* audit parquet — used to look up per-source
  metrics for the reconciliation report join.
- `--incomplete-parquet` (optional): only used to get the list of `source_id`s to
  probe; defaults to `incomplete_df.parquet` next to `--audit-parquet`. If your
  filtered incomplete file has all audit columns you can pass the same file for both.

**`probe` does NOT take `--bucket`/`--prefix`** — it only reads parquets and hits
the CoralNet website. `--bucket`/`--prefix` belong to `redownload`/`all`.
**Use `--dry-run` first.** Needs CoralNet credentials (see scraper module).

```bash
# Step 1 — probe (no bucket/prefix; pass same file for both if it has audit cols)
uv run coralnet-remediate probe \
  --audit-parquet audit.parquet \
  --incomplete-parquet incomplete.parquet \
  -v

# Step 2 — dry-run, then for real
uv run coralnet-remediate redownload \
  --report reconciliation_report.parquet \
  --bucket dev-datamermaid-sm-sources \
  --prefix coralnet-public-images \
  --dry-run -v

# Or do both at once
uv run coralnet-remediate all \
  --audit-parquet audit.parquet \
  --incomplete-parquet incomplete.parquet \
  --bucket dev-datamermaid-sm-sources \
  --prefix coralnet-public-images \
  --dry-run -v
```

### REDOWNLOAD_CSV does NOT fix a truncated image_list

When `probe` classifies a source as `redownload_csv` because
`image_list_covers_annotations=False`, the action is **incorrectly mapped** in
`scraper/remediate_incomplete.py`: `_action_download_kwargs(REDOWNLOAD_CSV)` sets
`download_images=False`, so `get_images()` is never called and `image_list.csv`
is never regenerated — only `annotations.csv` is re-downloaded.

**For truncated image_list sources, use `coralnet-refresh`** (the SageMaker
browse-page scraper), not `coralnet-remediate redownload`. See `/coralnet-scraping`.

## Diagnosing missing files (no tool in this repo yet)

There is no `diagnose_missing_files` module in this repository; an earlier version of this skill
described one from an unmerged branch. To work out why files in a resize checkpoint are missing,
join the checkpoint parquet against the audit and annotations parquets yourself (DuckDB over S3,
see "Reading the ETL parquets on S3" above) and sort each missing file into: never uploaded,
audit incomplete, deleted on CoralNet after the scrape, audit error, or unknown. Say plainly to the
user that this is a manual analysis, not a pipeline step.

## coralnet-resize

Resizes all images flagged `needs_resize=True` in the ETL images parquet and
uploads them to S3. Registered as both a console script and a SageMaker task.

| Flag | Default | Notes |
|------|---------|-------|
| `--run` | (required unless `--images-uri`) | ETL version tag, e.g. `20260623_nogit` |
| `--images-uri` | derived from `--run` | Override S3/local images parquet path |
| `--output-prefix` | `dev/images` | S3 prefix for resized output |
| `--threshold` | `2048` | Longest-edge pixel cap |
| `--bucket` | `dev-datamermaid-sm-sources` | |
| `--checkpoint` | `outputs/resize_checkpoint.parquet` | Local checkpoint path |
| `--checkpoint-s3-key` | derived from `--run` | S3 key to **push** the checkpoint to |
| `--pull-checkpoint` | off | Download a checkpoint before the run |
| `--pull-checkpoint-s3-key` | same as `--checkpoint-s3-key` | S3 key to **pull** from (e.g. a previous run's checkpoint) |
| `--push-checkpoint` | off | Upload the checkpoint (resumable job) |
| `--skip-scan` | off | Skip the S3 scan; build the todo list from pending checkpoint rows |
| `--workers-scan` / `--workers-resize` | `MERMAID_CORALNET_RESIZE_WORKERS` or `min(64, max(32, cpu*4))` | |
| `--checkpoint-every` | `1000` | |
| `-v/--verbose` | off | Debug logging |

**Finding the work** — by default the job lists the resized S3 prefix once and diffs it in memory
against the images parquet, so already-resized images are skipped without a checkpoint. The
current run YAML does exactly that and only pushes its own checkpoint:

```bash
# Set the version tag from the ETL rebuild S3 output, then launch:
MERMAID_CORALNET_RESIZE_RUN=20260623_nogit \
  uv run python scripts/launch_processing.py \
    --run-config sagemaker/runs/issue_130_coralnet_resize.yaml \
    --config-dir sagemaker/configs/coralnet-refresh/
```

This run YAML and `sagemaker/configs/coralnet-refresh/` live on the local `sagemaker-jobs`
branch, not in this repo (see `wiki/CoralNet-ETL.md`); check that branch out to launch.

To seed from a previous run's checkpoint instead, use `--pull-checkpoint
--pull-checkpoint-s3-key <old run's key>` and leave `--checkpoint-s3-key` at its default (this
run's path). **Never** point `--checkpoint-s3-key` at the old run's key: pull and push are
deliberately separate, and reusing one key makes the new job overwrite the old run's checkpoint
(the "wrong-path bug" documented in `_resolve_checkpoint_s3_keys`). Key startup log lines to watch:

```
Checkpoint: completed=N pending=0 failed=0         ← only when a local checkpoint exists (e.g. after --pull-checkpoint)
Scan complete: YYY images to resize                ← net new work only
```

## SageMaker run pattern (background-safe)

```bash
bash scripts/sync_env.sh                 # or: --no-pull on a feature branch
nohup uv run coralnet-etl all --bucket <b> --prefix <p> \
  > etl_$(date +%Y%m%d_%H%M%S).log 2>&1 &
tail -f etl_*.log
```

SageMaker ProcessingJob tasks: `coralnet-etl`, `coralnet-refresh`, `coralnet-resize`.
See `wiki/CoralNet-ETL.md` for launch commands; the CoralNet run YAMLs are on the local
`sagemaker-jobs` branch, not in this repo's `sagemaker/runs/`.

## Common mistakes

- **`ModuleNotFoundError: albumentations` (or torch)** on SageMaker → you ran
  bare `python`. Prefix with `uv run`. Deps are installed in the project `.venv`,
  not conda base.
- **`HTTP 403 Forbidden` / "No credentials" from DuckDB** when reading
  `s3://` → bare `ibis.read_parquet` opens an unconfigured connection. Use the
  ETL's `make_ibis_connection()` (`io.py`: `INSTALL httpfs` +
  `CREATE SECRET ... PROVIDER CREDENTIAL_CHAIN`). Fall back to a plain
  connection only for local-only paths so tests don't need AWS creds.
- **Output written to a local `s3:/...` folder** → `Path("s3://...")` collapsed
  the `//`. Join S3 output paths as strings; only `mkdir` for local dirs.
- **SageMaker IAM creds expire (~60 min)** → DuckDB httpfs does not auto-refresh;
  long audits re-create the connection/secret periodically (see `io.py`).
- **`uv add <typo>`** broke resolution before → a typo'd package makes the whole
  lockfile unsatisfiable. Don't add deps to "fix" a wrong-Python symptom.

## Related

- **`/coralnet-scraping`** — the live-scraping side: `coralnet-refresh` jobs,
  browse-page timeouts, shard/worker tuning, and how CoralNet responds to image
  size and load.
