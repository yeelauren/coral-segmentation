# Label mappings & class lists

Cleaned reference. Source files and capture date in `SOURCES.md`.

## CoralNet → MERMAID benthic attribute

Canonical mapping lives in `coralnet-to-mermaid.csv` (`coralnet_label,mermaid_benthic_attribute`).

> **Stale for training questions.** This CSV was cached from an older `*_temporary.json`. What a
> MermaidSeg run does is set by the live API / `configs/coralnet_to_mermaid_mapping.json` snapshot and
> recorded in `reports/coralnet_label_coverage.md`; prefer those when they disagree (see SKILL.md).

- **891** CoralNet labels total in the project config; **505 mapped** to a canonical MERMAID
  benthic attribute, **386 left null** (intentional drops — unknowns, non-benthic, unmapped
  one-offs, misspellings). Mapped labels resolve to **116 distinct** target attributes.
- **Drop policy:** a `null`/absent mapping means the label is *not* assigned a benthic attribute and
  **collapses to background** at training time (per `SourceLabelRegistry` in
  `mermaid-segmentation/.../label_mapping.py`). Examples of intentional drops: `not coral`,
  `unknown`, `ascidians`, `other`, `low tide partial mortality`, `xeniidae`.
- If a CoralNet label is not in the CSV, say so and treat it as background — do not invent a target.
- **Authoritative source at runtime:** the MERMAID API
  `/v1/classification/labelmappings/?provider=CoralNet`, which also carries the growth-form half of
  each mapping. The cached CSV is the *name→name* projection of the local project config
  (`coralnet_to_mermaid_mapping_temporary.json`) — good for offline lookup; use the API when you
  need provider IDs or growth forms.

### Distinct target attributes (with how many CoralNet labels map to each)

- Macroalgae (57)
- Hard coral (54)
- Sponge (51)
- Soft coral (33)
- Bare substrate (18)
- Acropora (18)
- Porites (18)
- Crustose coralline algae (17)
- Pocillopora (12)
- Turf algae (11)
- Transect tools (9)
- Montipora (8)
- Cyanobacteria (7)
- Gorgonian (7)
- Rubble (6)
- Seagrass (6)
- Pavona (5)
- Madracis (5)
- Other coral bleached (5)
- Dipsastraea (5)
- Sand (4)
- Halimeda (4)
- Millepora (4)
- Rock (3)
- Dark (3)
- Isopora (3)
- Echinopora (3)
- Leptastrea (3)
- Lobophora (3)
- Astreopora (3)
- Seriatopora (3)
- Cyphastrea (3)
- Zoanthid (3)
- Agaricia (3)
- Silt (3)
- Faviidae (3)
- Goniastrea (2)
- Algae covered substrate (2)
- Favites (2)
- Favia (2)
- Platygyra (2)
- Galaxea (2)
- Hydnophora (2)
- Heliopora (2)
- Diploastrea (2)
- Padina (2)
- Psammocora (2)
- Sargassum (2)
- Acanthastrea (2)
- Other coral dead (2)
- Astrea (2)
- Montastraea cavernosa (2)
- Background (2)
- Anemone (2)
- Sea cucumber (2)
- Tubipora (2)
- Sandalolitha (2)
- Mycetophyllia (2)
- Dictyota (1)
- Stylophora (1)
- Porites astreoides (1)
- Turbinaria-coral (1)
- Montastraea (1)
- Lobophyllia (1)
- Fungia (1)
- Leptoria (1)
- Merulina (1)
- Euphyllia (1)
- Mycedium (1)
- Orbicella faveolata (1)
- Pachyseris (1)
- Agaricia agaricites (1)
- Echinophyllia (1)
- Goniopora (1)
- Leptoseris (1)
- Turbinaria-algae (1)
- Symphyllia (1)
- Sea urchin (1)
- Siderastrea siderea (1)
- Alveopora (1)
- Orbicella annularis (1)
- Pectinia (1)
- Coscinaraea (1)
- Gardineroseris (1)
- Agaricia tenuifolia (1)
- Tridacna giant clam (1)
- Human-made structure (1)
- Colpophyllia natans (1)
- Herpolitha (1)
- Agaricia humilis (1)
- Madracis decactis (1)
- Orbicella franksi (1)
- Fish (1)
- Tubastraea (1)
- Stephanocoenia intersepta (1)
- Ctenactis (1)
- Oxypora (1)
- Giant clam (1)
- Caulastraea (1)
- Meandrina meandrites (1)
- Acropora cervicornis (1)
- Diploria labyrinthiformis (1)
- Orbicella (1)
- Plesiastrea (1)
- Acropora palmata (1)
- Stylocoeniella (1)
- Podabacia (1)
- Plerogyra (1)
- Favia fragum (1)
- Dichocoenia stokesii (1)
- Agaricia fragilis (1)
- Coeloseris (1)
- Polyphyllia (1)
- Cycloseris (1)
- Oulastrea (1)
- Acanthaster planci (1)

## Other source mappings (in `label_mapping.py`)
- **Coralscapes** (1..39 class names) → MERMAID BA names; static dict.
- **Catlin Seaview** label names → MERMAID BA names; static dict. Labels absent from the map
  collapse to background.
- All three feed `source_labels_to_target_labels`, the GPU helper that remaps a source label tensor
  to canonical MERMAID target indices at train time.

## Segmentation model classes

`segmentation-classes.csv` (`id,label,mermaid_name,kind,parent,root_category`) — the **78** output
classes of the hosted demo checkpoint (`demo/id2label.json`): `ignore` at id 0, then the 77-class
training `class_subset` in alphabetical order. Kinds: 51 `genus-or-attribute`, 10 `root-category`,
8 `species`, 2 `compound-class` (`turbinaria-coral`, `turbinaria-algae`, disambiguating the coral
genus from the macroalga), 5 `coralscapes-only` (`algae covered substrate`, `dark`, `human`,
`human-made structure`, `transect tools`: Coralscapes classes with no MERMAID benthic attribute),
1 `scene` (`background`) and 1 `ignore`. `kind`, `parent` and `root_category` come from
`benthic-hierarchy.csv`. Every MERMAID-backed label has a `mermaid_name` matching a canonical benthic
attribute exactly, which is a good integrity check when adding or renaming a class.

Regenerate it from `demo/id2label.json` whenever the demo checkpoint or the training `class_subset`
changes (it was 72 classes with `background` at id 0 until PR #152 on 2026-06-30).

## Growth forms & BA-GF combos
- Growth forms come from MERMAID `/v1/choices/` (the `growthforms` entry).
- Combine/split with the `::` separator (`combine_ba_gf` / `split_ba_gf` in `mermaid-classifier`).
  BA-only keeps the trailing separator in ID form (`<ba_id>::`) but drops it in readable form.
