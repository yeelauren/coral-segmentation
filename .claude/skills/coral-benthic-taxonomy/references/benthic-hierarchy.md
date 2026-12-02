# MERMAID benthic-attribute hierarchy

Cleaned reference. Captured from the MERMAID benthic-attribute set — see `SOURCES.md` for the file,
row count, and date. All 812 nodes share `status=90` (approved), so there is no proposed/superseded
noise to filter.

## Structure

A single tree, `parent_id → id`, with depth meaning:

| depth | rank | count | example |
|---|---|---|---|
| 0 | **root category** | 12 | `Hard coral`, `Soft coral`, `Macroalgae` |
| 1 | **family** (mostly) | 196 | `Acroporidae`, `Merulinidae` |
| 2 | **genus** (mostly) | 236 | `Acropora`, `Porites` |
| 3 | **species** (mostly) | 330 | `Acropora millepora` |
| 4–5 | sub-species / nested, or species under an order node | 38 | rare |

The 12 **root categories**: `Bare substrate`, `Crustose coralline algae`, `Cyanobacteria`,
`Hard coral`, `Macroalgae`, `Other`, `Other invertebrates`, `Rubble`, `Sand`, `Seagrass`,
`Soft coral`, `Turf algae`.

## Roll-up / roll-down

- **Roll up** a genus or species to its family and category by walking `parent` to the root
  (`get_ancestor_ids` in `mermaid-classifier/.../benthic_attributes.py`, root-first order). Example:
  `Acropora millepora → Acropora → Acroporidae → Hard coral`.
- **Roll down** a node to everything beneath it via `get_descendants` (depth-first by name).
- Lookups: use `genus-to-family.csv` for genus→family→category, or grep `benthic-hierarchy.csv`
  (`name,rank_guess,parent_name,root_category,status,depth`) for any node.

## Growth form (separate axis)

Growth form is independent of the BA tree (branching, massive, encrusting, …) and comes from the
MERMAID `/v1/choices/` endpoint. A full label is a **BA-GF combo** joined by `::`:
`Acropora::branching`. BA-only is `Acropora::` in ID form or `Acropora` as a readable name. See
`label-mappings.md`.

## Known quirks (don't silently "fix" the source)

- **Genera attached directly under a root category** (no family node): e.g. `Blastomussa`,
  `Pachyseris`, `Plerogyra`, `Physogyra`, `Oulastrea`, `Leptastrea`, `Plesiastrea` sit directly
  under `Hard coral`. They are not in `genus-to-family.csv` (no family to give); look them up in
  `benthic-hierarchy.csv`.
- **Species and condition classes at the family level**: some depth-1 nodes are species or
  condition classes hung directly off a root, e.g. `Acanthaster planci`, `Tridacna giant clam`,
  `Sea urchin` under Other invertebrates, `Bleached coral` and `Juvenile coral` under Hard coral,
  `Dead coral with algae` under Turf algae. `rank_guess` is heuristic: trust `depth` plus the
  binomial name shape over the rank label.
- **Order-level nodes, used unevenly**: `Scleractinia` sits under Hard coral and holds
  `Fungiidae`, `Lobophylliidae` and the genus `Solenastrea`, while most other coral families hang
  directly off Hard coral. `Octocorallia` under Soft coral holds `Helioporidae` (so `Heliopora`,
  blue coral, rolls up to **Soft coral**) and `Plexauridae`. Depth therefore isn't a reliable rank:
  `Fungia` is at depth 3. `genus-to-family.csv` picks genera by shape (a non-binomial node below the
  family level whose children are all species), not by depth.
- **`Non-scleractinian`** (holding `Coralimorph`) now sits under Other invertebrates, not Hard coral.
- Taxonomy revisions: the source uses current genus names (e.g. `Dipsastraea` rather than the older
  `Favia` for many species). Quote what the cache says.


## Hard coral families and genera

Families (and the `Scleractinia` order node) holding at least one genus, from `genus-to-family.csv`.
Genera attached directly to Hard coral are listed under Known quirks.

- **Acroporidae** (6 genera): Acropora, Alveopora, Anacropora, Astreopora, Isopora, Montipora
- **Agariciidae** (7 genera): Agaricia, Coeloseris, Gardineroseris, Helioseris, Leptoseris, Pavona, Undaria
- **Astrangiidae** (1 genera): Astrangia
- **Astrocoeniidae** (3 genera): Heterocyathus, Palauastrea, Stylocoeniella
- **Caryophylliidae** (2 genera): Caryophyllia, Paracyathus
- **Cladocoridae** (1 genera): Cladocora
- **Coscinaraeidae** (2 genera): Coscinaraea, Craterastrea
- **Dendrophylliidae** (8 genera): Balanophyllia, Cladopsammia, Dendrophyllia, Duncanopsammia, Heteropsammia, Rhizopsammia, Tubastraea, Turbinaria-coral
- **Diploastraeidae** (1 genera): Diploastrea
- **Euphylliidae** (8 genera): Catalaphyllia, Ctenella, Euphyllia, Fimbriaphyllia, Galaxea, Montigyra, Nemenzophyllia, Simplastrea
- **Faviidae** (6 genera): Colpophyllia, Erythrastrea, Favia, Manicina, Mussa, Scolymia
- **Fungiidae** (16 genera): Cantharellus, Ctenactis, Cycloseris, Danafungia, Diaseris, Fungia, Halomitra, Heliofungia, Herpolitha, Lithophyllon, Lobactis, Pleuractis, Podabacia, Polyphyllia, Sandalolitha, Zoopilus
- **Lobophylliidae** (11 genera): Acanthastrea, Acanthophyllia, Australophyllia, Cynarina, Echinomorpha, Echinophyllia, Homophyllia, Lobophyllia, Micromussa, Moseleya, Oxypora
- **Meandrinidae** (5 genera): Dendrogyra, Dichocoenia, Eusmilia, Gyrosmilia, Meandrina
- **Merulinidae** (23 genera): Astraeosmilia, Astrea, Australogyra, Barabattoia, Boninastrea, Caulastraea, Coelastrea, Cyphastrea, Dipsastraea, Echinopora, Favites, Goniastrea, Hydnophora, Leptoria, Merulina, Mycedium, Oulophyllia, Paraclavarina, Paragoniastrea, Paramontastraea, Pectinia, Platygyra, Trachyphyllia
- **Milleporidae** (1 genera): Millepora
- **Montastraeidae** (1 genera): Montastraea
- **Mussidae** (10 genera): Australomussa, Diploria, Hydnophyllia, Indophyllia, Isophyllia, Mycetophyllia, Parascolymia, Pseudodiploria, Sclerophyllia, Symphyllia
- **Oculinidae** (2 genera): Oculina, Orbicella
- **Pectiniidae** (1 genera): Physophyllia
- **Pocilloporidae** (4 genera): Madracis, Pocillopora, Seriatopora, Stylophora
- **Poritidae** (5 genera): Bernardpora, Goniopora, Porites, Stylaraea, Synarea
- **Psammocoridae** (1 genera): Psammocora
- **Rhizangiidae** (1 genera): Siderastrea
- **Scleractinia** (1 genera): Solenastrea
- **Siderastreidae** (3 genera): Anomastraea, Horastrea, Pseudosiderastrea
- **Stylasteridae** (2 genera): Distichopora, Stylaster
- **Tubiporidae** (1 genera): Tubipora
