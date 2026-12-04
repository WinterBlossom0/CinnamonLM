"""Second cleaning pass over the train and anneal shards written by clean_corpus.py; validation is not changed.
Removes three kinds of training documents that a code review found after the first pass:
- overlap_exact_index: near-copies of a validation document under the first pass's rule (word 5-gram Jaccard >= 0.5,
  or >= 50 shared 5-grams with >= 50 % containment), found with an exact index of all validation 5-grams; the first
  pass's chunk-hash prefilter missed pairs whose spacing or numbers differ.
- ftfy_about_encoding: documents changed by ftfy that are StackExchange posts or discuss encodings; there the
  "mojibake" is often the subject and ftfy reversed its meaning.
- phone_ambiguous: documents with a <PHONE> redaction that the first pass's rules could not label as a contact number.
Writes each shard to a temporary file, checks it in a separate process, then replaces the shard. Ledger in
<root>/cleaning/second_pass_changes.parquet, counts and new shard sha256 in <root>/cleaning/second_pass_summary.json.
Usage: second_pass.py [ROOT]; ROOT defaults to the corpus that holds this script."""
import hashlib
import json
import multiprocessing
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_corpus import WORD, normalize, phone_evidence, shingles, source_family, url_of  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent  # main() sets the corpus given on the command line
SHARDS = ["train/shard-00000.parquet", "train/shard-00001.parquet", "train/shard-00002.parquet",
          "anneal/shard-00000.parquet"]
ABOUT_ENCODING = re.compile(r"(?i)\b(?:encod\w*|utf-?8|utf-?16|charset|mojibake|unicode|latin-?1|iso-8859|"
                            r"windows-125\d|byte order mark|code ?page)\b")
LEDGER_SCHEMA = pa.schema([("document_id", pa.string()), ("split", pa.string()), ("source_id", pa.string()),
                           ("shard", pa.string()), ("reasons", pa.list_(pa.string())), ("details_json", pa.string())])

validation_ids: list[str] = []
validation_sizes: list[int] = []
validation_index: dict[int, list[int]] = {}


def build_validation() -> None:
    table = pq.read_table(ROOT / "validation/shard-00000.parquet", columns=["document_id", "text"])
    for document_id, text in zip(table.column("document_id").to_pylist(), table.column("text").to_pylist()):
        grams = shingles(WORD.findall(normalize(text)))
        for gram in grams:
            validation_index.setdefault(gram, []).append(len(validation_ids))
        validation_ids.append(document_id)
        validation_sizes.append(len(grams))


def overlaps(text: str) -> list[dict]:
    grams = shingles(WORD.findall(normalize(text)))
    shared = Counter(index for gram in grams for index in validation_index.get(gram, ()))
    hits = []
    for index, common in shared.items():
        union = len(grams) + validation_sizes[index] - common
        containment = max(common / len(grams), common / validation_sizes[index])
        if common / union >= 0.5 or (common >= 50 and containment >= 0.5):
            hits.append({"validation": validation_ids[index], "shared_5grams": common, "jaccard5": common / union})
    return hits


def decide(shard: str, ftfy_changed: set[str]) -> tuple[list[bool], list[dict]]:
    """keep flag for each row of the shard, and the ledger rows of the removed documents."""
    keep, ledger = [], []
    for batch in pq.ParquetFile(ROOT / shard).iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            reasons, details = [], {}
            hits = overlaps(row["text"])
            if hits:
                reasons.append("overlap_exact_index")
                details["overlaps"] = hits
            if row["document_id"] in ftfy_changed and (source_family(row["source_id"]) == "stackexchange"
                                                       or ABOUT_ENCODING.search(row["text"])):
                reasons.append("ftfy_about_encoding")
            labels = [label for label, _, _ in phone_evidence(row["text"], url_of(json.loads(row["metadata_json"])))]
            if "ambiguous" in labels:
                reasons.append("phone_ambiguous")
                details["phone_labels"] = dict(Counter(labels))
            keep.append(not reasons)
            if reasons:
                ledger.append({"document_id": row["document_id"], "split": shard.split("/")[0],
                               "source_id": row["source_id"], "shard": shard, "reasons": reasons,
                               "details_json": json.dumps(details)})
    return keep, ledger


def rewrite(shard: str, keep: list[bool]) -> dict:
    path = ROOT / shard
    temporary = path.with_suffix(".parquet.tmp")
    table = pq.read_table(path)
    if table.num_rows != len(keep):
        raise ValueError(f"{shard}: {table.num_rows} rows, {len(keep)} decisions")
    kept = table.filter(pa.array(keep))
    pq.write_table(kept, temporary, compression="zstd")
    check = subprocess.run([sys.executable, __file__, "--check", str(temporary), str(kept.num_rows)],
                           capture_output=True, text=True)
    if check.returncode != 0:
        raise RuntimeError(f"{shard}: the separate check failed: {check.stderr}")
    with temporary.open("rb") as file:
        os.fsync(file.fileno())
    os.replace(temporary, path)
    return {"shard": shard, "documents_before": table.num_rows, "documents_after": kept.num_rows,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def check(path: str, rows: int) -> None:
    table = pq.read_table(path)
    expected = ["document_id", "source_id", "text", "metadata_json"]
    if table.num_rows != rows or table.column_names != expected:
        raise SystemExit(f"{path}: {table.num_rows} rows {table.column_names}, expected {rows} {expected}")
    if len(set(table.column("document_id").to_pylist())) != rows:
        raise SystemExit(f"{path}: duplicate document IDs")


def work(shard: str) -> tuple[str, list[bool], list[dict]]:
    ledger = pq.read_table(ROOT / "cleaning/changes.parquet", columns=["document_id", "reasons"]).to_pylist()
    ftfy_changed = {row["document_id"] for row in ledger if "ftfy_encoding" in row["reasons"]}
    return (shard, *decide(shard, ftfy_changed))


def main(root: Path) -> None:
    global ROOT
    ROOT = root.resolve()
    if pa.__version__ != "25.0.0":
        raise SystemExit(f"pyarrow {pa.__version__}: the published shards were written by pyarrow 25.0.0")
    if (ROOT / "cleaning/second_pass_summary.json").exists():
        raise SystemExit("the second pass already ran on these shards")
    build_validation()  # before the fork, so the workers share the index
    with multiprocessing.get_context("fork").Pool(len(SHARDS)) as pool:
        decisions = pool.map(work, SHARDS)
    shards, ledger = [], []
    for shard, keep, removed in decisions:
        shards.append(rewrite(shard, keep))
        ledger.extend(removed)
    pq.write_table(pa.Table.from_pylist(ledger, schema=LEDGER_SCHEMA), ROOT / "cleaning/second_pass_changes.parquet",
                   compression="zstd")
    counts = Counter((row["split"], source_family(row["source_id"]), reason) for row in ledger for reason in row["reasons"])
    summary = {"python": sys.version.split()[0], "pyarrow": pa.__version__, "removed": len(ledger),
               "reasons": {"/".join(key): value for key, value in sorted(counts.items())}, "shards": shards}
    (ROOT / "cleaning/second_pass_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({key: summary[key] for key in ("removed", "shards")}, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check(sys.argv[2], int(sys.argv[3]))
    else:
        main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
