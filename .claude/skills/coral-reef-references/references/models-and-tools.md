# Coral reef & marine CV models and tools

Cached reference. Captured 2026-06-22 and re-checked against the sources on 2026-12-02 — see
`SOURCES.md` for canonical URLs.

---

## CoralSCOP — foundation model for dense coral segmentation
First foundation model for automatic **dense** coral-reef segmentation. CVPR 2024 **Highlight**.

- **What it does**: identifies and delineates irregular coral boundaries across granularities —
  coral/non-coral, growth form, genus — via a **parallel semantic branch** added inside a
  SAM-style mask decoder. Strong **zero-shot** segmentation of unseen coral images.
- **Built on SAM**: SAM segments boundaries well but needs human point/box prompts; CoralSCOP adds
  semantics and dense automatic generation. Also supports point/box/text prompts
  (mask-referring + instruction-following modes), and a "train with negatives" strategy to cut
  false positives.
- **Training**: CoralMask (see datasets ref); pre-training optimizes the whole model on ~1.3M
  masks, then the encoder is frozen for user-defined / instruction-following tuning (only the
  decoder MLP / CLIP text path is tuned).
- **Use it for**: sparse→dense conversion, dense coral-cover statistics, bleached-coral analysis,
  feeding masks into 3D reconstruction — anywhere you have images but no dense labels.
- **Repo**: `github.com/zhengziqiang/CoralSCOP` · project page `coralscop.hkustvgd.com`.
- **Run inference** (ViT-B checkpoint `vit_b_coralscop.pth`, from Dropbox link in repo):
  ```bash
  conda env create -f coral.yaml && conda activate coralscop
  python test.py --model_type vit_b --checkpoint_path ./checkpoints/vit_b_coralscop.pth \
    --iou_threshold 0.72 --sta_threshold 0.62 \
    --test_img_path ./demo_imgs/ --output_path ./demo_imgs_output --gpu 0 --point_number 32
  # outputs COCO-RLE JSON masks; visualize with coralscop_visualization.py
  ```
  `iou_threshold` drops low-confidence masks; `sta_threshold` drops low-stability masks. Training
  code was not released as of the cached README.
- **Citation**: Zheng et al. 2024 (`ziqiang2024coralscop`).

## DeepReefMap — scalable 3D semantic mapping of reefs
Semantic 3D reconstruction from ego-motion GoPro video: depth/SfM + semantic segmentation → labeled
3D point clouds.

- **Repo**: `github.com/eceo-epfl/deepreefmap` (Apache-2.0) · paper arXiv:2309.12804 (Sauder et
  al.). The original `josauder/mee-deepreefmap` is deprecated and points there.
- **Current version**: installed with `uv` (extras such as `gopro` for GoPro telemetry, Linux
  x86-64 only, and `train`); choose a camera with `--camera-profile` (GoPro Hero 10 and 12
  profiles ship; other cameras need calibrating). It now offers several reconstruction backends
  (e.g. `scsfmlearner`) and a SegFormer segmenter. Read its README for commands: the old repo's
  `--fps`, `intrinsics.json` and `sfm/train_sfm.py` workflow no longer applies.
- **Trade-off to discuss**: photogrammetric accuracy vs processing speed.

## EarthToolsMaker — coralreef-conservation
Open-source benthic-segmentation pipeline for monitoring coral cover in marine protected areas.

- **Data**: ReefSupport sources — Seaview, Reefolution, CoralSeg (from the earlier cache; not
  re-verified against the README on 2026-12-02).
- **Repo**: `github.com/earthtoolsmaker/coralreef-conservation` (MIT).
- **Use it for**: an end-to-end, deployment-oriented reference pipeline rather than a single model.

## VIAME — Video and Image Analytics for Multiple Environments
Open platform for object detection, tracking, annotation, and species classification. It started
as a marine toolkit ("Marine Environments") and now describes itself as a general computer-vision
toolkit.

- **Use it for**: building fish/organism detection + tracking + annotation pipelines on transect or
  camera video, and as an annotation tool. Pairs with YOLO/Faster R-CNN/DETR detectors.

## SPARROW (formerly PyTorch-Wildlife / CameraTraps), Microsoft AI for Good
Conservation-AI tools; origin of **MegaDetector**. Renamed in 2026: "PyTorch-Wildlife is now
SPARROW Playground".

- **MegaDetector**: detects animals/people/vehicles in camera-trap imagery — the standard
  first-pass filter for camera-trap review (Beery, Morris & Yang 2019).
- **Where things live now** (checked 2026-12-02): `microsoft/CameraTraps` redirects to the hub
  `microsoft/Biodiversity`; `microsoft/Pytorch-Wildlife` redirects to `microsoft/SPARROW-Playground`
  (notebooks and scripts); inference is `sparrow-engine` (`pip install sparrow-engine`,
  `microsoft/SPARROW-Engine`, MIT). The `PytorchWildlife` PyPI package stops at 1.3.1. Model repos:
  `microsoft/MegaDetector`, `MegaDetector-Classifier`, `-Acoustic`, `-Overhead`
  (`-Sonar` is listed as coming soon and doesn't exist yet).
- **Use it for**: underwater/overhead camera-trap detection and species classification,
  bioacoustics, edge field deployments.
- **Cite**: Hernandez et al. 2024 (PyTorch-Wildlife framework); Beery et al. 2019 (MegaDetector).

## BioCLIP — foundation model for the tree of life
CLIP-architecture vision model for general organismal biology; the base ReefNet fine-tunes for
zero/few-shot coral ID.

- **Training**: TreeOfLife-10M (450K+ taxa) + iNat21 + BIOSCAN-1M + EOL. Beat baselines by 16–17%
  absolute on fine-grained biological classification; learns a tree-of-life-aligned hierarchy.
- **Library**: `open_clip`; the HF model `imageomics/bioclip` is MIT. Zero-shot and few-shot usage
  examples are in the HF model repo's `examples/` (not the GitHub repo).
- **Use it for**: zero/few-shot species ID when labeled data is scarce; ReefNet's
  `finetuned-bioclip` specializes it for corals.

## Segmentation / detection architectures used in underwater work
- **Segmentation**: SegFormer (MiT-B2), DINOv2 / DINOv3 + linear-probe or light decoder heads,
  DeepLabV3+, U-Net variants via `segmentation-models-pytorch`. DINOv3 + linear probe is the
  MermaidSeg house pattern (see `deep-learning-python`, `pytest-models` skills).
- **Detection/tracking**: YOLO, Faster R-CNN, DETR for fish/organism detection in frames.
- **Foundation/promptable**: SAM, CoralSCOP (coral-specialized SAM), BioCLIP.
- **Augmentation**: Albumentations tuned for underwater — color jitter for blue/green cast,
  geometric transforms, CutMix/MixUp. Mirror the real turbidity/attenuation distribution.
- **Transfer learning**: adapt ImageNet / large pretrained encoders to underwater with limited
  labels; expect domain shift and validate cross-site.
