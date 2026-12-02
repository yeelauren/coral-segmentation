# Coral reef & marine CV datasets

Cached reference. Captured 2026-06-22 and re-checked against the sources on 2026-12-02 — see
`SOURCES.md` for canonical URLs. Re-verify before quoting in a publication.

---

## CoralNet
Web platform for coral-reef image analysis and the largest public benthic annotation repository.

- **Scale** (site's "Sitewide Statistics", 2026-12-02): 8,281 sources, 5,980,324 images,
  309,435,408 point annotations. It grows continuously; quote with a date.
- **Annotation model**: *point*-based — annotators place points on an image and assign a taxonomic
  label from a customizable **label set**. Not dense masks.
- **Organization**: images grouped into **sources** (a survey/project), each public or private.
- **Automation**: provides automated classifiers and deep feature extractors trained per-source;
  used widely as a benchmarking baseline for benthic classification.
- **Access**: `https://coralnet.ucsd.edu/`. Has a user forum, docs, and an open-source GitHub repo.
  Label sets map to MERMAID benthic attributes via API in the MermaidSeg workflow.
- **In this repo**: the `coralnet-etl` and `coralnet-scraping` skills handle pulling and reconciling
  CoralNet source/image data on S3.

## MERMAID (Marine Ecological Research Management Aid)
Authenticated platform + API for reef survey data (benthic attributes, growth forms, fish, point
annotations).

- **API base URL**: `https://api.datamermaid.org/v1`
- **Stack**: Django + Django REST Framework over PostgreSQL (Amazon RDS), AWS-hosted.
- **Auth**: OAuth2 / JWT for project data (e.g. `sites/` returns 401 without a token). Create an
  account at `https://collect.datamermaid.org/`. Reference data is public without a token:
  `benthicattributes/`, `fishspecies/`, `choices/`, `classification/labelmappings/`, and
  `projects/` (which returns nothing unauthenticated).
- **Key resources/paths**: top-level `projects`, `sites`, `fishspecies`, `benthicattributes`,
  `choices`. Observation data is **project-scoped**, e.g.
  `projects/<project_id>/beltfishes/sampleunits/`; there is no top-level `sampleunits/` or
  `beltfishes/` (both 404).
- **Responses**: JSON by default. Only the aggregated (project-scoped) views offer `.../csv/` and
  `.../geojson/`; plain resources such as `fishspecies/csv/` 404. Paginated:
  `count` / `next` / `previous` / `results`, 100 per page by default; `?limit=5000` returns all 812
  benthic attributes in one page (the exact cap isn't documented).
- **Query params**: filter by field (`?genus=<uuid>`), `?ordering=genus__name`, `?search=Abalistes`,
  multi-value `?site_name=KOE01,Lhok%20Weng`.
- **In MermaidSeg**: also reachable as S3 Parquet at `s3://coral-reef-training/mermaid/`.
- **Docs**: `https://mermaid-api.readthedocs.io/` and `https://datamermaid.org/documentation/mermaid-api`.

## Coralscapes
First general-purpose **dense** semantic-segmentation dataset for coral reefs — the "Cityscapes of
reefs."

- **HF dataset**: `EPFL-ECEO/coralscapes` · license Apache-2.0.
- **Scale**: 2,075 images at 1024×2048 px, 174k polygons, **39 benthic classes**, from 35 dive
  sites in 5 Red Sea countries.
- **Splits**: train 1,517 (27 sites) / val 166 (3 sites) / test 392 (5 sites). Site-disjoint splits
  → tests cross-site generalization by construction.
- **Class design** (39): substrate (sand, rubble, unknown hard substrate, algae-covered substrate),
  coral growth form / genus × condition, where the states vary by class (branching, meandering,
  massive/meandering and other coral have alive·dead·bleached; table acropora alive·dead; acropora,
  pocillopora and stylophora alive only), genus-ish classes (millepora, turbinaria), fauna (fish, sea urchin, sea cucumber, clam, anemone, sponge, crown-of-thorns), plus
  scene classes (human, transect line/tools, trash, background, dark). Full id→name→color table in
  `SOURCES.md` source file.
- **Citation**: Sauder et al. 2025, *The Coralscapes Dataset*, arXiv:2503.20000.
- **Note**: same authors as DeepReefMap (Sauder, Tuia, EPFL ECEO).
- **CoralscapesV2**: the v1 card now says "CoralscapesV2 is out ... Consider using V2 instead"
  and points to `josauder/coralscapesV2` (HF dataset, not gated). The numbers above are v1;
  check the V2 card before relying on them. The repo's `coralscapes_v2` dataset class reads V2.

## ReefNet
Large-scale **hard-coral genus classification** benchmark with explicit domain-generalization
splits.

- **Paper**: arXiv:2510.16822, *ReefNet: A Large-Scale Dataset and Benchmark for Fine-Grained
  Coral Reef Recognition*.
- **Scale**: ~925K hard-coral point annotations from 76 CoralNet sources plus an independently
  collected Al-Wajh dataset, mapped to **WoRMS** taxonomy. The benchmark itself is a filtered,
  expert-audited subset: **479,027 annotations, 39 labels** (38 genera + Fungiidae). Quote the
  benchmark numbers when comparing results.
- **Benchmarks**: within-source *and* cross-source (held-out Al-Wajh test) — use the cross-source
  split to measure how well a classifier transfers to unseen reefs.
- **Dataset on HF**: `ReefNet/ReefNet-1.0` — **not gated**, license CC BY-NC-SA 4.0. It holds the
  annotation CSV/XLSX files; images are fetched from CoralNet with
  `github.com/ReefNet-Project/coralnet_crawler`. (`ReefNet/ReefNet` does not exist.)
- **Models on HF**: `ReefNet/vit_global`, `ReefNet/beit_global`, `ReefNet/finetuned-bioclip`
  (BioCLIP fine-tuned for coral; MIT, like BioCLIP), plus newer repos (e.g. a Qwen3-VL LoRA); list
  them at `huggingface.co/ReefNet`.

## CoralMask
The training dataset behind CoralSCOP (see models reference for CoralSCOP itself).

- **Paper-reported**: 41,297 densely labeled coral images, 330,144 coral masks.
- **Released (copyright-pruned) version**: 38,928 images / 299,557 masks — train 38,098 img /
  289,805 masks, test 830 img / 9,752 masks. Pre-training uses ~1.3M masks.
- **Access**: request form linked from the CoralSCOP repo (`SOURCES.md`).

## Fish-Vista
Multi-task fish image dataset for species + trait analysis.

- **HF dataset**: `imageomics/fish-vista`.
- **Tasks / configs**: `species_classification`, `trait_identification`, `trait_segmentation`
  (each with its own CSV splits, incl. leave-out-species and manual-annotation test sets for
  trait_identification → tests generalization to unseen species).
- **Scope**: ~1,900 species; classification, trait identification, and trait segmentation.
- **Use**: the HF "Use this dataset" button loads only CSVs; full images/masks need the repo's
  download instructions.
- **License**: mixed — images keep their original (mostly Creative Commons) licenses, some CC-BY-ND
  images are downloaded by script rather than redistributed. Check the card before reuse.

## Other monitoring programs (pointers, not cached in depth)
- **Reef Check** — volunteer/citizen-science global reef monitoring.
- **AIMS LTMP** — Australian Institute of Marine Science Long-Term Monitoring Program (GBR).
- **NOAA NCRMP** — National Coral Reef Monitoring Program (US reefs).
- **ReefSupport** (Seaview, Reefolution, CoralSeg) — said to be the data behind the EarthToolsMaker
  pipeline (not re-verified 2026-12-02).
