"""Builds the mini pretraining corpus from the upstream release: download the pinned revision, run the first cleaning
pass (clean_corpus.py), run the second pass (second_pass.py), and compare each shard with expected_sha256.json.
Usage: pipeline.py ROOT [--record], where ROOT is an empty folder that receives the corpus (about 3.3 GB);
--record writes expected_sha256.json from this run instead of comparing.
Needs requirements.txt and g++; the shard checksums depend on the pyarrow and Python versions."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = "SlayerLab/minimal-en-corpus-2b-v2"
REVISION = "ef0ab06943e40ed4f882b0798b1756e99bbb1410"
DOWNLOAD = ["train/*.parquet", "anneal/*.parquet", "validation/*.parquet", "manifests/*", "README.md", "LICENSE"]
PYTHON = (3, 14)  # Unicode 16.0: the normalization and \w of the cleaning depend on it


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main(root: Path, record: bool) -> None:
    if sys.version_info[:2] != PYTHON:
        raise SystemExit(f"Python {PYTHON[0]}.{PYTHON[1]} is required")
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPOSITORY, repo_type="dataset", revision=REVISION, local_dir=root, allow_patterns=DOWNLOAD)
    (root / "cleaning").mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "clean_corpus.py"), "--root", str(root), "--work", str(root / "cleaning/work")],
                   check=True)
    subprocess.run([sys.executable, str(HERE / "second_pass.py"), str(root)], check=True)
    shards = sorted(str(path.relative_to(root)) for split in ("train", "anneal", "validation")
                    for path in (root / split).glob("*.parquet"))
    if record:
        (HERE / "expected_sha256.json").write_text(json.dumps({name: sha256(root / name) for name in shards}, indent=1))
        return
    expected = json.loads((HERE / "expected_sha256.json").read_text())
    if sorted(expected) != shards:
        raise SystemExit(f"shard names {shards} differ from {sorted(expected)}")
    wrong = {name: digest for name, digest in expected.items() if sha256(root / name) != digest}
    if wrong:
        raise SystemExit(f"shards differ from the published corpus: {sorted(wrong)}")
    print(f"all {len(expected)} shards equal the published corpus")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] == ["--record"])
