# Sources & provenance

Cached from local MermaidSeg repos on **2026-06-22**; the benthic-attribute tree, `genus-to-family.csv`
and `segmentation-classes.csv` were regenerated on **2026-12-02** (see their rows). The cache is the offline source of truth;
refresh from the live MERMAID API or the repos when something is missing, then update the date.

| What | Source (local repo path / API) | Cached as |
|---|---|---|
| Benthic-attribute tree (812 nodes, status 90; regenerated from the live API 2026-12-02) | live: `https://api.datamermaid.org/v1/benthicattributes/?limit=5000` (the `mermaid-api/src/data/benthic_attribute.csv` seed is older: 738 nodes, last changed 2024-07) | `benthic-hierarchy.csv`, `genus-to-family.csv`, `benthic-hierarchy.md` |
| Roll-up / BA-GF logic | `mermaid-classifier/mermaid_classifier/common/benthic_attributes.py` | distilled in `benthic-hierarchy.md` / `label-mappings.md` |
| CoralNet→MERMAID mapping (891 labels, 505 mapped) | `mermaid-segmentation/configs/coralnet_to_mermaid_mapping_temporary.json` · live: `/v1/classification/labelmappings/?provider=CoralNet` | `coralnet-to-mermaid.csv`, `label-mappings.md` |
| Source-label remapping (Coralscapes, Catlin Seaview) | `mermaid-segmentation/mermaidseg/dataset_reconciliation/label_mapping.py` | distilled in `label-mappings.md` |
| Segmentation class list (78 = `ignore` + 77 classes; regenerated 2026-12-02) | `coral-segmentation/demo/id2label.json` (post-#152) | `segmentation-classes.csv` |
| Growth forms / morphology (11 canonical; names re-checked against the live API 2026-12-02) | live: `https://api.datamermaid.org/v1/choices/` (`growthforms`) | `growth-forms.md` (+ distilled in `label-mappings.md`) |
| Extra CoralNet/ReefCheck mapping CSVs | `mermaid-api/src/data/CoralNetMermaidMatched…labels.csv`, `RC_benthic_label_set_20240820_mapped - New.csv` | not cached (superseded by the API mapping) |

## Refresh

The MERMAID API is the canonical live source. Mirror the helpers in `benthic_attributes.py`:

```python
import urllib.request, json
r = json.loads(urllib.request.urlopen(
    "https://api.datamermaid.org/v1/benthicattributes/?limit=5000").read())
attrs = r["results"]   # each has id, name, parent
```

Then rebuild `benthic-hierarchy.csv` / `genus-to-family.csv` by resolving `parent` and walking to
the root. For the CoralNet mapping use `/v1/classification/labelmappings/?provider=CoralNet`
(paginated via `next`). Keep the cache *clean* — canonical names only, no aliases/misspellings.
