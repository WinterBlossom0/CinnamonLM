# Mini pretraining corpus

A cleaned version of [Minimal EN Corpus 2B v2](https://huggingface.co/datasets/SlayerLab/minimal-en-corpus-2b-v2)
(revision `ef0ab06943e40ed4f882b0798b1756e99bbb1410`), about 2 B tokens, with a validation split that shares no article
with the training text, for pretraining runs that pick checkpoints by validation loss. Research use only.

Dataset: [WinterBlossom/mini-pretraining-corpus](https://huggingface.co/datasets/WinterBlossom/mini-pretraining-corpus)

## Audit of the upstream release

`audit/` checks the downloaded release before cleaning:

- All Parquet files, row counts, split memberships and metadata hashes match the upstream manifests; the split rule
  (seeded xxHash64 rank per source) reproduces validation and anneal exactly.
- No duplicate document IDs, byte-identical texts or normalized whole-document texts across the corpus.
- Near-copy search: validation text indexed with winnowed fingerprints, every training document scanned, candidate pairs
  confirmed by word 5-gram Jaccard ≥ 0.5, or ≥ 50 % containment with ≥ 50 shared 5-grams. 162 flagged pairs involve
  15 validation documents (143 of them one forum terms-of-use page); real article copies are among them.
- Source shares of validation and train + anneal differ by at most 0.41 percentage points of words.
- 5,231 documents with mojibake; numeric content replaced by the upstream `<PHONE>` redaction in math tables and citations.

## Cleaning

`cleaning/clean_corpus.py` rewrites the release in place, shard by shard, and records each removed or changed document
in `cleaning/changes.parquet` and the counts and new shard sha256 in `cleaning/summary.json`.

| Step | Rule | Train | Anneal | Validation |
|---|---|---:|---:|---:|
| Overlap | Flagged near-copy partners of validation and shared normalized URLs; validation keeps its upstream membership except one boilerplate page | −15 | −5 | −1 |
| Encoding | ftfy 6.3.1 `fix_encoding` (`replace_lossy_sequences=False`); 18 of 32 code edits rejected after review | 5,802 changed | 909 changed | 11 changed |
| Residual damage | ≥ 5 mojibake markers and ≥ 1 per 1,000 characters after repair | −214 | −30 | 0 |
| `<PHONE>` | Redaction that replaced numbers (tables, DOIs, page ranges); contact-number redactions stay | −2,566 | −365 | 0 |
| Gutenberg | Licence header and footer stripped; book text kept as an exact slice | 997 changed | 0 | 2 changed |

After cleaning, the same near-copy audit finds 0 flagged pairs, 0 normalized exact matches and 0 shared URLs between
validation and train + anneal (`audit/cleaned_independent_verification.json`, `summary.json`).

## Result

| Split | Documents | Words |
|---|---:|---:|
| train | 1,358,359 | 1,128,256,464 |
| anneal | 159,765 | 106,801,465 |
| validation | 3,893 | 3,180,413 |

Words are Unicode `\w+` matches.

## Layout

| Path | Content |
|---|---|
| `cleaning/` | Cleaning script, change ledger, summary with shard sha256 |
| `audit/` | Audit of the upstream release (`fingerprints.cpp` is the near-copy detector), its results, check of the cleaned shards |
| `upstream/` | Dataset card and licence of the upstream release |
| `manifests/` | Upstream manifests: sources, splits, decontamination, checksums |

## Limits

- Paraphrases and overlaps below the audit thresholds are not checked.
- The cleaning ran once on the downloaded release; a replay from a fresh download has not been run.
- Benchmark decontamination is the upstream one; its 6,642 removed documents are verified absent, the matching was not rerun.
- 21,362 train documents keep contact-number `<PHONE>` placeholders; 1,034 keep encoding markers below the threshold;
  six Gutenberg books embedded in DCLM web pages keep their licence header.
