# Mini pretraining corpus

[Minimal EN Corpus 2B v2](https://huggingface.co/datasets/SlayerLab/minimal-en-corpus-2b-v2) cleaned so that its
validation split shares no article with the training text: about 2 B tokens of English web, educational, math,
encyclopedia, book, paper and code text. Research use only.

Dataset: [WinterBlossom/mini-pretraining-corpus](https://huggingface.co/datasets/WinterBlossom/mini-pretraining-corpus)

| Step | Train | Anneal | Validation |
|---|---:|---:|---:|
| Near-copies of validation, shared URLs | −18 | −6 | −1 (boilerplate page) |
| Mojibake repaired (ftfy) | 5,802 | 909 | 11 |
| Unrepairable encoding damage | −214 | −30 | 0 |
| ftfy edits of text about encodings (meaning reversed) | −117 | −17 | 0 |
| `<PHONE>` redaction that replaced or may replace numbers | −7,650 | −650 | 0 |
| Gutenberg licence text stripped | 997 | 0 | 2 |
| **Documents after** | **1,353,155** | **159,462** | **3,893** |

After cleaning, an exact index of all validation word 5-grams finds no training document with Jaccard ≥ 0.5 or ≥ 50 % containment.
`cleaning/pipeline.py` rebuilds the corpus from the pinned upstream revision and checks every shard against `cleaning/expected_sha256.json`.

| Folder | Content |
|---|---|
| `cleaning/` | Pipeline, both cleaning passes, change ledgers, counts, expected checksums, pinned requirements |
| `upstream/`, `manifests/` | Upstream card, licence and manifests |
