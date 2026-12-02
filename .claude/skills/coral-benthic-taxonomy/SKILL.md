---
name: coral-benthic-taxonomy
description: >-
  Canonical reference for coral and benthic taxonomy as used in the MermaidSeg project — genus,
  species, family, and MERMAID benthic-attribute names, the parent/child hierarchy, growth forms,
  and the source→MERMAID label mappings (CoralNet, Coralscapes, Catlin Seaview) plus the
  segmentation model's class list. Use whenever a task needs to know what family a genus belongs
  to, how a species/genus rolls up to a higher benthic attribute or category, whether a label is a
  valid canonical MERMAID benthic attribute, what a CoralNet label maps to, what the segmentation
  model's classes are, the canonical coral growth forms / morphology, or how benthic-attribute +
  growth-form combos are encoded. Triggers on genus, species, family, taxonomy, benthic attribute,
  growth form, morphology, morphological feature, branching / massive / encrusting / tabular /
  foliose / corymbose / digitate, label set, label mapping, CoralNet label, roll up / rollup /
  aggregate to family, "what family is Acropora", "what growth forms does Acropora take", "is X a
  valid label", class list. The clean canonical data is cached under references/ so you don't hit the
  MERMAID API every time, and it stays available if the API or repos are unreachable. For what a training run does with a label it
  points to the repo's mapping snapshot and coverage report. NOT for choosing a model/dataset or general reef CV
  literature — that's `/coral-reef-references`.
---

# Coral & Benthic Taxonomy

Canonical, cleaned taxonomy reference for MermaidSeg. Answers "what family / genus / species is
this", "how does it roll up", "is this a valid MERMAID benthic attribute", and "what does this
source label map to" — from cached project data, not a live API call.

**Scope note:** this is *clean canonical data*. It deliberately omits CoralNet aliases,
misspellings, and unmapped one-offs. The cache reflects the MERMAID benthic-attribute set and the
project's mapping configs as of the capture date in `references/SOURCES.md`; re-derive from the
live API only when you need something the cache lacks, then add it back.

## What training actually does: check the repo first

The cached files below are for names and the hierarchy. For "what does a MermaidSeg run do with
this label", the repo is the authority, and it has moved on from the cache:

1. **Which classes a run trains:** `training.class_subset` plus `label_roll_up` in the run's
   `configs/training_config*.yaml` (76–77 classes today, with roll-up on). Labels roll up to the
   nearest ancestor in the subset; anything that reaches no subset class becomes background.
2. **CoralNet id → MERMAID attribute:** training fetches the live MERMAID API
   (`/v1/classification/labelmappings/?provider=CoralNet`) and falls back to the committed
   snapshot `configs/coralnet_to_mermaid_mapping.json` (keyed by CoralNet **id**, not name).
3. **What happened to each CoralNet id in the training data:** `reports/coralnet_label_coverage.md`
   / `.parquet` (`status`: `in-subset`, `mapped-out-of-subset`, `unmapped`, with `mapped_target`
   and `final_target`) and `reports/coralnet_unmapped_labels.md` (names and ids of every unmapped
   label; these train as background/ignore).

So for a CoralNet label name: find its id (in `reports/coralnet_unmapped_labels.md`, or the
source's `labelset.csv`), then its row in the coverage report. Use `coralnet-to-mermaid.csv` only
if the repo has nothing, and **say which source you used**. When the cache and the repo disagree,
the repo wins. Known example: the cache maps `bleached pocillopora` to `Hard coral`, but the
bleached Pocillopora labels in the training data (ids 2074, 2036, 4521) are unmapped and train as
background.

## The model in one minute

- A **benthic attribute (BA)** is a node in a single MERMAID taxonomy tree: **12 root categories →
  family → genus → species** (812 nodes as of 2026-12-02; some families sit under order nodes such as `Scleractinia`). Example path: `Hard coral → Acroporidae →
  Acropora → Acropora millepora`. Roll-up = walk parents toward the root; roll-down = walk
  children.
- A **growth form (GF)** is a *separate* axis (branching, massive, encrusting, …). A full label is
  a **BA-GF combo** written `benthic_attribute::growth_form` (separator `::`, from
  `mermaid-classifier`). BA-only is `Acropora::` (trailing separator) in ID form, or just
  `Acropora` as a readable name.
- **Source labels** (CoralNet provider IDs, Coralscapes 1..39, Catlin Seaview) are mapped *into*
  canonical MERMAID BA names. Labels with no mapping collapse to background at training time.

## Which reference to load

- **`references/benthic-hierarchy.md`** — the 12 root categories, how rank/roll-up works, the full
  Hard-coral family→genus outline, and known source quirks. Read this for "what family / how does
  it roll up" questions.
- **`references/benthic-hierarchy.csv`** — all 812 attributes: `name, rank_guess, parent_name,
  root_category, status, depth`. Grep this for an exact parent/category lookup.
- **`references/genus-to-family.csv`** — 231 genera → family → root_category. The fast lookup for
  "what family is genus X".
- **`references/label-mappings.md`** + **`references/coralnet-to-mermaid.csv`** — a name→name
  CoralNet→MERMAID mapping (505 entries) cached from an older `*_temporary.json` config, plus the
  drop policy, the distinct target attributes, the live API endpoints, and the BA-GF convention.
  Orientation only: for what training does, use the repo files above.
- **`references/growth-forms.md`** — coral **morphology**: the 11 canonical MERMAID growth forms
  (branching, massive, encrusting, tabular, …) with definitions and typical genera, why morphology
  is a separate axis from taxonomy, and related morphological vocabulary. Read this for growth-form
  / morphological-feature questions.
- **`references/segmentation-classes.csv`** — the model's output classes: `ignore` (id 0) plus the
  77-class `class_subset` the training configs use, in the hosted demo checkpoint's id order
  (`demo/id2label.json`). Columns: `id`, `label` (as the model emits it, lowercase), `mermaid_name`,
  `kind`, `parent`, `root_category`. Ids are the demo checkpoint's; a run with a different subset
  (e.g. `training_config_dinov3_base.yaml`, 76 classes without `human`) has different ids, so check
  the run's own `id2label` before quoting one.
- **`references/SOURCES.md`** — provenance, capture date, and how to refresh from the live API.

## How to answer well

- **Quote canonical names exactly** as they appear in the cache (e.g. `Crustose coralline algae`,
  `Dipsastraea` not the old `Favia` where the source has moved on). The label strings are
  load-bearing — a typo silently becomes a different/!invalid class.
- **For roll-ups**, give the full path to the root category, not just the immediate parent — that's
  what downstream aggregation (`get_ancestor_ids` in `mermaid-classifier`) actually does.
- **For mapping questions**, follow "What training actually does" above: coverage report and
  snapshot first, `coralnet-to-mermaid.csv` only as a fallback. If a label is in neither, say so and
  note it would collapse to background rather than inventing a mapping. Mention that the live API
  may have changed since the snapshot and the report were generated.
- **Flag data-quality reality** when relevant: some genera attach directly under a root category
  (no family node), and a few nodes are misranked in the source. Don't silently "correct" the
  source — surface the quirk. See `benthic-hierarchy.md` § Known quirks.
