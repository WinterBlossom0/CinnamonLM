# Kaggle runs

How to run the arms of this project on Kaggle (2x T4) with your own account. Every arm in `results/` is already run.

## Requirements

- `pip install kaggle`, Python 3 and Kaggle credentials (`~/.kaggle/kaggle.json`, or the `KAGGLE_API_TOKEN` variable).
- A phone-verified account: the kernels need internet access.

## Names

`OWNER` is your Kaggle username.

| Kind | Name | Purpose |
|---|---|---|
| dataset | `OWNER/recursion-comparison-src` | the source files |
| CPU kernel | `OWNER/recursion-comparison-data` | TinyStories packed into tokens; run once |
| GPU kernel | `OWNER/recursion-comparison-<arm>` | one arm, 3 seeds; `-` for `_` in the arm name |
| GPU kernel | `OWNER/recursion-comparison-smoke` | the checks, a shortened run and kernel timings of the given arms |

## Steps

1. `python push.py src` uploads the source files and waits until the dataset is ready.
2. `python push.py data` runs the data kernel. Wait for `COMPLETE` (`python push.py status recursion-comparison-data`).
3. `python push.py smoke <arm>` runs the checks and a shortened run of an arm. `python push.py train <arm>` runs the arm.
4. `python push.py pull <arm>` downloads the metrics, the weights and the log into `kaggle_output/<arm>` and warns for each
   metrics.json whose `code_sha256` differs from the local code.

`python push.py build --owner OWNER` writes the same folders for the kaggle CLI without network access.
The arm kernel runs `check.py` before training; a failed check stops it.

## Cost

Each GPU session runs seeds 0 and 1 in parallel, then seed 2 on both GPUs; it uses GPU quota for its full wall time.
Measured: `mamba3_xielu_dca_muon_eq` took 1.9 h. Kaggle runs at most 2 GPU sessions at the same time.

A rerun of a seed does not repeat its numbers exactly: the compiled backward adds with atomics in a random order. Compare
the mean of the 3 seeds.

## Failures

- `packed tokens missing`: the data kernel did not finish, or the GPU kernel does not list it as a source.
- `token SHA-256 ... expected ...`: the data differs from the data of the reported runs.
- `source dataset not attached`: the dataset version was not ready when the kernel started; push the kernel again.
- `FAIL: <message>` from `check.py`: the arm failed its checks on this GPU, and the kernel stopped before training.
