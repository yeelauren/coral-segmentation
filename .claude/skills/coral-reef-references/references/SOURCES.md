# Sources & provenance

Every external reference this skill relies on, with its canonical URL and what's cached locally.
All items retrieved **2026-06-22**. If you refresh an item, update its row and the date, and fold
new facts into `datasets.md` / `models-and-tools.md` so the cache stays the source of truth.

`Cache` column: **verbatim** = full upstream doc mirrored here · **distilled** = key facts folded
into a reference file · **link** = pointer only (re-fetch on demand).

| Topic | Canonical URL | Cache | Where |
|---|---|---|---|
| Google DL Tuning Playbook | https://github.com/google-research/tuning_playbook | link | — (no longer mirrored; summarised in SKILL.md "Hyperparameter tuning") |
| CoralSCOP (repo) | https://github.com/zhengziqiang/CoralSCOP | distilled | `models-and-tools.md` |
| CoralSCOP (project page) | https://coralscop.hkustvgd.com/ | link | — |
| CoralSCOP paper | CVPR 2024 (Highlight); PDF via project page | distilled | `models-and-tools.md` |
| CoralMask dataset | request form linked in CoralSCOP repo | distilled | `datasets.md` |
| DeepReefMap (repo) | https://github.com/eceo-epfl/deepreefmap (old `josauder/mee-deepreefmap` is deprecated) | distilled | `models-and-tools.md` |
| DeepReefMap paper | https://arxiv.org/abs/2309.12804 | link | — |
| Coralscapes (HF dataset) | https://huggingface.co/datasets/EPFL-ECEO/coralscapes | distilled (+full class table in raw card) | `datasets.md` |
| Coralscapes paper | https://arxiv.org/abs/2503.20000 | link | — |
| CoralscapesV2 (HF dataset) | https://huggingface.co/datasets/josauder/coralscapesV2 | link | — |
| ReefNet models | https://huggingface.co/ReefNet | distilled | `datasets.md` |
| ReefNet dataset | https://huggingface.co/datasets/ReefNet/ReefNet-1.0 (not gated, CC BY-NC-SA 4.0) · paper https://arxiv.org/abs/2510.16822 | distilled | `datasets.md` |
| BioCLIP | https://huggingface.co/imageomics/bioclip · https://github.com/Imageomics/bioclip | distilled | `models-and-tools.md` |
| Fish-Vista (HF dataset) | https://huggingface.co/datasets/imageomics/fish-vista | distilled | `datasets.md` |
| CoralNet | https://coralnet.ucsd.edu/ | distilled | `datasets.md` |
| MERMAID API | https://api.datamermaid.org/v1 · https://mermaid-api.readthedocs.io/ | distilled | `datasets.md` |
| MERMAID data guide | https://datamermaid.org/documentation/mermaid-api | link | — |
| MERMAID account | https://collect.datamermaid.org/ | link | — |
| EarthToolsMaker coralreef | https://github.com/earthtoolsmaker/coralreef-conservation | distilled | `models-and-tools.md` |
| SPARROW (formerly PyTorch-Wildlife / CameraTraps) | https://github.com/microsoft/Biodiversity · https://github.com/microsoft/SPARROW-Playground · https://github.com/microsoft/SPARROW-Engine | distilled | `models-and-tools.md` |
| MegaDetector | https://github.com/microsoft/MegaDetector | distilled | `models-and-tools.md` |
| VIAME | https://www.viametoolkit.org/ · https://github.com/VIAME/VIAME | link | — |

## Refreshing the cache

GitHub READMEs (fast, no auth for public repos):
```bash
gh api repos/<owner>/<repo>/readme --jq '.content' | base64 -d > out.md
```
HuggingFace dataset/model cards:
```bash
curl -sL "https://huggingface.co/datasets/<id>/raw/main/README.md" -o out.md   # datasets
curl -sL "https://huggingface.co/<id>/raw/main/README.md" -o out.md            # models
```
Web pages: fetch and re-distill the key facts; don't paste raw HTML into the reference files.
