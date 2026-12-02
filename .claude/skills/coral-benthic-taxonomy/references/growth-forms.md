# Coral morphology — growth forms

Growth form is the **morphological axis**, separate from the benthic-attribute (taxonomy) tree. It
describes the *shape* of a colony, not what it is taxonomically — the same genus can occur in
several growth forms, and the same growth form spans many genera. A full MermaidSeg label is a
**benthic-attribute + growth-form combo**, written `benthic_attribute::growth_form` (e.g.
`Acropora::Branching`). See `label-mappings.md` for the `::` encoding rules.

## Canonical MERMAID growth forms (11)

From the live MERMAID API `/v1/choices/` (`growthforms` entry). Captured 2026-06-22 and re-checked
against the live API on 2026-12-02: same 11 names (see `SOURCES.md`). These are the only valid
growth-form names; quote them exactly.

The **Typical genera** column is coral-biology reference knowledge, not API data: MERMAID doesn't
record which growth forms a genus takes. Where the live CoralNet label mappings pair a genus with a
growth form, they agree with the table (e.g. `Acropora (digitate)` → Acropora + Digitate,
`Acropora (tabulate)` → Acropora + Plates or tables), but most rows have no mapping evidence either
way.

| Growth form | Morphology | Typical genera |
|---|---|---|
| **Arborescent** | Tree-like, tall open branches with secondary branching; high structural complexity | *Acropora* |
| **Branching** | Repeatedly dividing branches, more subdivided than digitate | *Acropora*, *Pocillopora*, *Seriatopora*, *Stylophora* |
| **Columnar** | Vertical column/finger projections without secondary branching | *Porites*, *Isopora* |
| **Corymbose** | Many short branchlets off a horizontal base, radiating to a flat-topped corymb | *Acropora* (e.g. *A. nasuta*) |
| **Digitate** | Finger-like projections, no secondary branches | *Acropora*, *Montipora* |
| **Encrusting** | Thin sheet adhering closely to the substrate, following its contour | *Montipora*, *Porites*, *Leptastrea* |
| **Foliose** | Leaf- or plate-like whorls / fronds standing off the substrate | *Echinopora*, *Montipora*, *Pavona* |
| **Massive** | Solid boulder / dome / mound, low surface complexity | *Porites*, *Diploastrea*, *Goniastrea* |
| **Mushroom coral** | Free-living, mostly solitary disc/dome corals (not attached) | Fungiidae (*Fungia*, *Ctenactis*, *Herpolitha*) |
| **Plates or tables** | Horizontal flattened plate or tabletop on a central stalk | tabular *Acropora* |
| **Submassive** | Intermediate between massive and branching — knobs, wedges, short columns or small mounds | *Porites*, *Pocillopora*, *Stylophora* |

## Why morphology is a separate axis

- **One genus, many forms**: in the live CoralNet mappings *Acropora* alone is paired with
  arborescent, branching, corymbose, digitate, encrusting, plates or tables and submassive, so
  growth form carries information taxonomy doesn't.
- **Ecological signal**: growth form drives structural complexity / rugosity, which maps to habitat
  provision and reef health — branching/arborescent/tabular add 3D structure; massive/encrusting are
  low-relief and more bleaching-resistant.
- **Annotation reality**: in MERMAID, growth form is recorded per observation alongside the benthic
  attribute, so a label is the BA-GF *combo*. CoralNet→MERMAID label mappings (via
  `/v1/classification/labelmappings/`) carry a `growth_form_name` field, but it is usually empty:
  only 93 of 836 CoralNet mappings set one (2026-12-02), and many of those sit on generic labels
  (`Hard coral` + growth form) or on non-corals (`Macroalgae`, `Sponge`, `Bryozoan` with Encrusting,
  Branching, Massive). So growth form is not coral-only in practice, and most labels carry no
  growth form at all. The cached name→name CSV in `label-mappings.md` is BA-only; pull the API
  mapping when you need the growth-form half.

## Related morphological vocabulary (not MERMAID growth-form values)

These describe finer skeletal/colony morphology and show up in coral biology and some datasets, but
are **not** part of the 11-value MERMAID growth-form choice list — don't use them as growth-form
labels:

- **Corallite-level**: corallite size/spacing, septa, columella, plocoid/meandroid/cerioid
  arrangement — used for genus/species ID but not recorded as growth form.
- **Other colony descriptors** seen in the literature: *laminar*, *bushy*, *caespitose*,
  *hispidose*, *solitary*. Map these onto the nearest canonical growth form (e.g. laminar → Foliose
  or Plates/tables; caespitose/bushy → Branching) rather than inventing a new value.
