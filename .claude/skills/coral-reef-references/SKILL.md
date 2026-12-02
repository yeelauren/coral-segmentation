---
name: coral-reef-references
description: >-
  Coral reef domain knowledge and computer-vision reference for marine ecological data. Use
  whenever a task touches benthic image segmentation, coral reef classification, marine camera
  traps, underwater video, or citizen-science reef data — to recall which dataset, model,
  benchmark, or API to reach for, the key facts about it, and where it lives. Triggers on coral,
  reef, benthic, CCA, growth form, coral cover, bleaching, underwater imagery, CoralNet, MERMAID,
  Coralscapes, CoralSCOP, ReefNet, DeepReefMap, Fish-Vista, VIAME, SPARROW (formerly PyTorch-Wildlife/CameraTraps),
  MegaDetector, BioCLIP, photo-quadrat, point-intercept transect, and sparse-to-dense annotation.
  Prefer this skill over a web search for these references — the canonical facts, model IDs,
  dataset cards and API endpoints are cached under references/ so they stay available even if a
  source goes offline.
---

# Coral Reef CV Expert

Domain reference for coral-reef marine ecology and the computer-vision tooling around it. This
skill is **knowledge, not a pipeline** — it tells you which dataset/model/benchmark fits a
question and gives you the cached facts to act on. For hands-on model and training work in the
MermaidSeg codebase, the `coral-cv-expert` / `coral-ml-expert` agents do the building; reach
here when you need to recall *what exists in the field* and *where it lives*.

## How to use this skill

The detailed, citable facts live in `references/` so they don't bloat context until needed. Load
the file that matches the question:

- **`references/datasets.md`** — CoralNet, MERMAID, Coralscapes, Fish-Vista, ReefNet, CoralMask:
  what each is, sizes, classes, access paths, licenses, citations.
- **`references/models-and-tools.md`** — CoralSCOP, DeepReefMap, VIAME, SPARROW (formerly PyTorch-Wildlife) /
  MegaDetector, EarthToolsMaker, BioCLIP, and the segmentation/detection architectures used in
  underwater work: checkpoints, repos, how to run them, what they're good for.
- **`references/SOURCES.md`** — provenance index: canonical URL and retrieval date for every
  cached item, so a reader can re-verify or refresh.

Quote specific numbers (image counts, class counts, IoU, fps) and cite the source from
`SOURCES.md` rather than recalling from memory — the cache exists precisely so these stay exact.
If a fact isn't in the cache and matters, fetch it from the canonical URL in `SOURCES.md` and
**add it to the relevant reference file** so the next run doesn't have to.

## Domain expertise

### Coral reef ecology
- Benthic classification hierarchies: hard coral genera (*Acropora*, *Pocillopora*, *Porites*,
  *Montipora*, *Millepora*), soft coral, macroalgae, crustose coralline algae (CCA), turf algae,
  rubble, sand, and other substrate.
- **Morphology / growth form** is a *second axis* alongside taxonomy. The canonical MERMAID set is
  11 growth forms — arborescent, branching, columnar, corymbose, digitate, encrusting, foliose,
  massive, mushroom coral, plates/tables, submassive (full definitions + typical genera in the
  `/coral-benthic-taxonomy` skill's `growth-forms.md`). It matters for CV because:
  - **One genus spans many forms** (*Acropora* alone is arborescent/branching/corymbose/digitate/
    tabular), so a model often predicts a **benthic-attribute × growth-form combo**, not a genus
    alone — and datasets reflect this (Coralscapes classes are growth-form × liveness, e.g.
    *branching alive*, *massive/meandering bleached*, *table acropora dead*).
  - **Morphology disambiguates look-alikes** where color/texture under turbid water do not, and is
    often more reliably labeled than genus.
  - **Structural complexity / rugosity** (high for branching/arborescent/tabular, low for massive/
    encrusting) is the ecological payload of 3D reconstruction (DeepReefMap) and a reef-health
    signal — branching forms provide habitat; massive/encrusting are more bleaching-resistant.
  - Watch the **long tail**: rare growth forms (mushroom, columnar) are under-represented and easily
    collapsed into commoner classes.
- Monitoring methodologies: photo-quadrats, point-intercept transects, video transects, and
  structure-from-motion surveys.
- Ecological indicators: coral cover, diversity indices, bleaching severity, community-composition
  shifts. Outputs are only useful if they map back to these — see Validation below.

### Data challenges (why underwater CV is its own thing)
- **Water conditions**: turbidity, blue/green color cast, and wavelength-dependent light
  attenuation shift the input distribution with depth and site. Augmentation must reflect this.
- **Annotation sparsity**: most labels are *sparse points* (CoralNet/MERMAID style), not dense
  masks. Sparse-to-dense conversion (superpixels/PLAS, or a foundation model like CoralSCOP) is a
  recurring step.
- **Class imbalance**: dominant substrate (sand, rubble, CCA) vs rare coral genera — long-tailed.
- **Domain shift**: across regions, depths, and camera systems. Always check cross-site, not just
  within-site, generalization (ReefNet provides explicit cross-source benchmarks).
- **Label noise**: citizen-science and inter-annotator variability is real; treat ground truth as
  noisy.

## Technical guidance

### Choosing an approach
- **Dense semantic segmentation**: SegFormer (MiT-B*), DINOv2/DINOv3 with linear or light decoder
  heads, DeepLabV3+, U-Net (`segmentation-models-pytorch`). DINOv3 + linear probe is the
  MermaidSeg house style — see `deep-learning-python` and `pytest-models` skills for the codebase
  contracts.
- **Sparse points only, no dense masks**: reach for CoralSCOP (zero-shot dense coral masks) or
  PLAS-style superpixel propagation to bootstrap dense labels.
- **Genus-level hard-coral classification**: ReefNet pretrained ViT/BEiT, or BioCLIP for
  zero/few-shot organismal ID. Evaluate on ReefNet's cross-source split for transferability.
- **Fish / mobile fauna detection in video**: YOLO/Faster R-CNN/DETR; VIAME for the annotation +
  tracking pipeline; SPARROW / MegaDetector for camera-trap-style review.
- **3D reef structure**: DeepReefMap-style SfM + semantic segmentation from ego-motion GoPro video.
- **Interpretability for scientists**: concept bottleneck models (visual features → ecological
  concepts → classification) when marine scientists need to trust the *why*.

### Loss and metrics
- Losses: cross-entropy, focal (long tail), dice (segmentation overlap), concept-bottleneck
  (classification + concept BCE), class-weighted variants.
- Metrics: mean IoU, per-class IoU (watch the rare classes), pixel accuracy, F1 — **plus** an
  ecological-relevance check such as coral-cover accuracy. A model can have good mIoU while getting
  the ecology wrong.

### Hyperparameter tuning
Follow Google Research's *Deep Learning Tuning Playbook*
(https://github.com/google-research/tuning_playbook, CC BY 4.0; not cached here): classify each knob as
scientific / nuisance / fixed per round, start from AdamW + a proven architecture, use the largest
batch size the hardware allows (a constraint, not a tuning lever), apply LR warmup + gradient
clipping, prefer quasi-random search over grid, and adopt changes only on strong evidence with a
confound checklist. Log every experiment's config.

## Validation — the ecological gate
Before calling a result good, check it the way a marine scientist would:
- Are per-class IoUs acceptable for the *rare coral* classes, not just substrate?
- Does predicted coral cover track the labeled cover across sites?
- Did the model overfit one reef region or conflate taxonomic resolution with capacity?
- For 3D/video: is there temporal consistency across frames, and does depth/scale look physical?

## Response guidelines
- Ground recommendations in the cached references and marine-ecology reasoning; explain *why* an
  architecture suits underwater imagery.
- Flag ecological pitfalls explicitly (region overfitting, taxonomic over-reach, ignoring the long
  tail).
- Give citations/links from `references/SOURCES.md` when pointing at a dataset, model, or paper.
