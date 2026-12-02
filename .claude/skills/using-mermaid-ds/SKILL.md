---
name: using-mermaid-ds
description: >-
  Router for MermaidSeg (coral reef segmentation) work: picks the right
  project agent or skill and the order to use them in. Use at the start of a
  MermaidSeg task that spans several areas (e.g. new experiment end to end,
  debugging a failed run, adding a dataset or model) or when it's unclear which
  project agent or skill (coral-* or mermaid-*) fits — training/loss debugging, config review, SageMaker
  and MLflow, S3 datasets, CoralNet ETL and scraping, taxonomy, notebooks.
---

# Using mermaid-ds

This skill dispatches your task to the right specialist. Read your question, identify the domain, and route you to the best agent or skill.

The agents live in `.claude/agents/` and the skills in `.claude/skills/` of this repo, so they load for anyone who opens the repo in Claude Code.

## Quick Signals

| You want to... | Route to |
|---|---|
| Run/debug the CoralNet ETL pipeline — audit, build annotations/images parquet, remediate incomplete sources | `/coralnet-etl` skill |
| Scrape CoralNet, run/tune `coralnet-refresh`, debug browse timeouts or worker counts | `/coralnet-scraping` skill |
| Recall which coral/marine dataset, model, benchmark, or API to use — facts, model IDs, dataset cards, citations, cached docs (CoralSCOP, ReefNet, Coralscapes, MERMAID/CoralNet, DeepReefMap, BioCLIP) | `/coral-reef-references` skill |
| Look up coral genus/species/family or MERMAID benthic attributes, roll a label up to its family/category, check if a label is canonical, or map a CoralNet/Coralscapes label to MERMAID / the segmentation class list | `/coral-benthic-taxonomy` skill |
| Judge this project's imagery and labels: imbalance, rare taxa, annotation quality, preprocessing and augmentation, ecological sense of predictions | `coral-cv-expert` agent |
| Debug model training, loss functions, PyTorch code | `coral-ml-expert` agent |
| Monitor or debug a SageMaker job (failed, hung, slow, silent death), MLflow tracking, spot resume, image builds and ECR pushes | `coral-mlops-expert` agent |
| Design dataset classes, S3 pipelines, data quality | `coral-data-expert` agent |
| Set up, validate, dry-run and launch a training run (run YAML + split configs) | `/run-experiment-project` skill |
| See what a config trains on: sample and class counts, imbalance, per-source breakdown | `/explore-dataset-project` skill |
| Write model tests and validate shapes | `/pytest-models` skill |
| Check reproducibility best practices | `/training-reproducibility-runbook` skill |
| Build/debug a concept bottleneck model — concept mapping, `ConceptBottleneckDINOv3`, intervention, concept loss | `coral-cbm-expert` agent |
| Pre-flight checklist on split config YAMLs (schema, required fields, launch command) — read-only | `mermaid-experiment-reviewer` agent |
| Check configs against the actual code (model/loss/mode compatibility, multi-dataset wiring) — read-only | `mermaid-experiment-reviewer-internals` agent |
| Review Jupyter notebooks for quality, cell order, reproducibility | `mermaid-notebook-reviewer` agent |
| Simplify recently modified code, mermaid-segmentation conventions | `mermaid-code-simplifier` agent |
| Set up or debug a SageMaker Studio JupyterLab lifecycle config (LCC) | `/sagemaker-lcc-setup` skill |
| SageMaker Studio + Jupyter practices — uv on EFS, idle timeouts, disconnect-safe logging, MLflow resume, notebook jobs | `/sagemaker-jupyter` skill |
| Get PyTorch patterns for this project | `/deep-learning-python` skill |
| Run ML integration tests | `/ml-pipeline-integration-tests` skill |

## How It Works

**Step 1:** Describe your task (debug training, explore dataset, launch experiment, etc.)

**Step 2:** I identify domain signals:
- "debug NaN loss" / "model output" / "gradient" → `coral-ml-expert`
- "which dataset/model/benchmark" / "what is CoralSCOP/ReefNet/Coralscapes" / "MERMAID API endpoint" / "cite this" → `/coral-reef-references` (domain knowledge & cached references)
- "what family is this genus" / "benthic attribute" / "growth form" / "roll up to family" / "is this a valid label" / "map CoralNet label" / "segmentation classes" → `/coral-benthic-taxonomy` (canonical taxonomy & label mappings)
- "class imbalance" / "rare taxa" / "augmentation" / "preprocessing" → `coral-cv-expert` (hands-on imagery work)
- "CoralNet audit/annotations/images parquet" / "source N image count" → `/coralnet-etl`; "coralnet-refresh" / "scrape timeout" / "worker count" → `/coralnet-scraping`
- "how many images/annotations" / "which classes are rare in this config" → `/explore-dataset-project`
- "job failed" / "sm-logs" / "MLflow" / "spot resume" / "ECR push" → `coral-mlops-expert`
- "launch a run" / "new experiment" / "run YAML" / "sm-validate" → `/run-experiment-project`
- "same seed, different results" / "resume or fork?" → `/training-reproducibility-runbook`
- "S3 path" / "dataset class" / "Parquet" → `coral-data-expert`
- "review my config" / "pre-flight" / "will this config work with the code" → `mermaid-experiment-reviewer` (checklist) or `mermaid-experiment-reviewer-internals` (code-aware); both read-only
- "concept bottleneck" / "CBM" / "concept mapping" / "intervention" → `coral-cbm-expert`
- "review notebook" / "cell order" / "kernel restart" → `mermaid-notebook-reviewer`
- "simplify" / "refactor" / "reduce complexity" on mermaid code → `mermaid-code-simplifier`
- "LCC" / "lifecycle config" / "space won't start" / "idle timeout" / "output froze" → `/sagemaker-lcc-setup` or `/sagemaker-jupyter`

**Step 3:** Route to the specialist. For a skill, load it and follow it; for an agent, delegate the task with the context you already have (file paths, run YAML, job name, error text) so it doesn't start from zero.

**Nothing fits?** Answer directly. Don't force a route: generic Python, git or AWS questions with no MermaidSeg angle don't need a specialist.

## Common Flows

Multi-step work goes through several specialists in order:

- **New experiment, end to end:** `/run-experiment-project` (write the run YAML, `make sm-validate`) → `mermaid-experiment-reviewer-internals` (does the model/loss/mode combination exist in the code?) → `/training-reproducibility-runbook` (pin image tag and data version) → `make sm-dry-run` / `make sm-launch` → `coral-mlops-expert` (monitor, debug).
- **Failed SageMaker run:** `coral-mlops-expert` (`make sm-status` → `sm-errors` → `sm-metrics`) → `coral-data-expert` if it's data-loading or host RAM, `coral-ml-expert` if it's NaN loss or GPU OOM → fork a new run YAML (don't edit the old one).
- **New model or loss:** `/deep-learning-python` (contracts) → implement → `/pytest-models` (unit tests) → `/ml-pipeline-integration-tests` (one-step and smoke tests) → new run via the first flow.
- **New or changed dataset:** `coral-data-expert` (dataset class, S3) → `/coral-benthic-taxonomy` (label mapping) → `/explore-dataset-project` (counts, imbalance) → `coral-cv-expert` (does the data make ecological sense?).
- **CBM work:** `coral-cbm-expert` throughout, with `/coral-benthic-taxonomy` for concept/label questions.

## Key Specialist Contacts

### Domain Agents

- **[coral-cv-expert]** — Coral reef CV, DINOv3, dataset analysis, preprocessing
- **[coral-ml-expert]** — PyTorch, training, loss functions, debugging
- **[coral-mlops-expert]** — Experiments, checkpoints, SageMaker, reproducibility
- **[coral-data-expert]** — S3, datasets, data quality, performance
- **[coral-cbm-expert]** — Concept bottleneck models, concept hierarchy, intervention
- **[mermaid-experiment-reviewer]** — Read-only config pre-flight checklist
- **[mermaid-experiment-reviewer-internals]** — Read-only config review against model/loss/mode code
- **[mermaid-notebook-reviewer]** — Notebook quality and reproducibility review
- **[mermaid-code-simplifier]** — Behavior-preserving simplification of recent changes

### Utility Skills

- **[/run-experiment-project]** — Validate YAML config + launch training
- **[/explore-dataset-project]** — Analyze dataset structure and statistics
- **[/pytest-models]** — Model test patterns and shape contracts
- **[/training-reproducibility-runbook]** — Reproducibility checklist
- **[/deep-learning-python]** — Project-specific PyTorch patterns
- **[/ml-pipeline-integration-tests]** — Integration test patterns
- **[/sagemaker-jupyter]** — SageMaker Studio + Jupyter practices
- **[/sagemaker-lcc-setup]** — LCC create/attach/verify runbook
- **[/coralnet-etl]**, **[/coralnet-scraping]** — CoralNet ETL pipeline and scraper
- **[/coral-reef-references]**, **[/coral-benthic-taxonomy]** — Domain references and canonical taxonomy

## Examples

**You ask:** "I'm getting NaN loss mid-training and I'm not sure why."
**I route:** `coral-ml-expert` agent → they ask about learning rate, batch size, label smoothing, etc.

**You ask:** "Can I resume from checkpoint epoch 50 but with different hyperparameters?"
**I route:** `/training-reproducibility-runbook` skill → changed hyperparameters means a fork (new run YAML and `run-name`), not a resume.

**You ask:** "Should I use benthos_yuval or pacific_labeled_corals for this experiment?"
**I route:** `coral-cv-expert` agent → they discuss dataset provenance and ecology.

**You ask:** "Before I launch this training run, can you check my config?"
**I route:** `/run-experiment-project` skill → validates YAML, flags issues, offers to launch.

**You ask:** "Show me how to write tests for my model's forward pass."
**I route:** `/pytest-models` skill → concrete test patterns with shape contracts.

**You ask:** "The coralnet-refresh jobs keep timing out / failing at login."
**I route:** `/coralnet-scraping` skill — first thing to check is whether CoralNet itself is up:
```bash
curl -s -o /dev/null -w "http=%{http_code} ttfb=%{time_starttransfer}s\n" \
  --max-time 30 https://coralnet.ucsd.edu/accounts/login/
```
If `http=000`, CoralNet is down — don't launch. Otherwise tune worker count down to 2–3; see `wiki/CoralNet-ETL.md` for full guidance.

**You ask:** "Does my config actually work with ConceptBottleneckLoss?"
**I route:** `mermaid-experiment-reviewer-internals` agent → checks mode/loss/model pairing against the code; use `mermaid-experiment-reviewer` for the field-by-field checklist instead.

**You ask:** "My concept head outputs the same value for every pixel."
**I route:** `coral-cbm-expert` agent → collapsed-concept diagnosis.

**You ask:** "The space won't start after I attached the LCC."
**I route:** `/sagemaker-lcc-setup` skill → troubleshooting table; `/sagemaker-jupyter` for the script itself.

**Overlap notes:** `/run-experiment-project` sets up, validates *and launches*; the two `mermaid-experiment-reviewer*` agents only review and never launch; `coral-mlops-expert` takes over once a job exists. `coral-cv-expert` works with this project's own datasets; `/coral-reef-references` is for external datasets, models and literature (which public dataset or model to use, citations). `/sagemaker-lcc-setup` is the runbook (console/CLI steps); `/sagemaker-jupyter` is the background and script content.

## SageMaker failures

For SageMaker launch and job failures, see `wiki/SageMaker-Jobs.md` ("Common launch errors" and "Debug a failed job"), or route to `coral-mlops-expert`.
