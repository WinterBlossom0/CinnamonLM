# Task: resume a language-model training run on Modal

You are an agent working for a person who has a Modal account. Your goal is to continue a paused training run from update 18,886 (the end of epoch 1 of 3) to update 37,772 (the end of epoch 2) on one Modal B200 GPU, then download the results and report. Train exactly one epoch: always stop at update 37,772 and never continue to epoch 3, even if asked, because the run's owner plans each epoch separately.

Keep working until every step below is done and checked; stop to ask your person only where a step says so or when you cannot go on without them. When the run is done and checked, report and stop. Do not change the code, add features or run anything that this file does not list.

## Cost and time

- Epoch 2 costs about 25 USD and takes about 3.3 hours (18,886 updates at about 0.62 s each, plus about 5 minutes of startup).
- Before step 4 starts the GPU, tell your person this cost and get a yes, because the money is theirs.

## Rules, with their reasons

- Use the volume names `cinnamon-mini-tokens` and `cinnamon-runs` exactly, because `cloud/modal_app.py` reads these names.
- Do not edit any file in `cinnamon_lm/`, and do not pass options other than `--stop-at`. The learning-rate schedule (56,658 updates in total), the batch (48 x 2,048 tokens per update) and the seed are stored in the checkpoint; the code refuses to resume, or the run stops matching the earlier epoch, if they change.
- Use only the `--train` entrypoint. The other entrypoints of `modal_app.py` are speed tests that cost GPU money and give nothing for this task.
- Only a B200 fits the run: it uses 133 GiB of GPU memory. Do not switch to another GPU.
- If a volume of either name already exists in the account and holds other files, stop and ask your person, because a reused volume can resume the wrong run or overwrite their data.

## Steps

### 1. Tools

```bash
pip install -U modal huggingface_hub
modal profile current
```

If `modal profile current` shows no profile, ask your person to run `modal setup`; it needs their browser login.

### 2. Download and unpack (about 4.7 GB)

```bash
hf download WinterBlossom/run-bundle --local-dir bundle
cd bundle
tar xzf code.tar.gz
```

Check: `checkpoint.pt` is 1,122,538,079 bytes; `tokens/` holds 10 files, 3,722,800,541 bytes in total; `cinnamon_lm/cloud/modal_app.py` exists.

### 3. Upload data and checkpoint to Modal (run from `bundle/`)

```bash
modal volume create cinnamon-mini-tokens
modal volume put cinnamon-mini-tokens tokens tokens
modal volume create cinnamon-runs --version 2
modal volume put cinnamon-runs checkpoint.pt mini_e1/checkpoint.pt
```

Check: `modal volume ls cinnamon-mini-tokens tokens` lists the 10 token files, and `modal volume ls cinnamon-runs mini_e1` lists `mini_e1/checkpoint.pt`.

### 4. Start the run (after your person agreed to the cost)

```bash
cd cinnamon_lm
modal run --detach cloud/modal_app.py --train mini_e1 --options="--stop-at 37772"
```

Always use `--stop-at 37772`, never a larger value. The command streams the log; run it in the background and keep its output in a file. `--detach` keeps the run alive when the local command ends. The printed URL contains the app ID (`ap-...`).

Check within the first 10 minutes:
- The first log line starts with `{'start': 18886, 'per_update': 48, 'length': 2048, 'seed': 0, ...`. Any other `start` value means the checkpoint was not found: stop the app and recheck step 3.
- Lines `{'update': ..., 'loss': ..., 'tok/s': ...}` follow every 10 updates. Expected: loss about 3.0 to 3.3, `tok/s` about 155,000 to 160,000 (the first line is lower because of startup).

### 5. Watch the run

- Logs: `modal app logs APP_ID`. Stop it: `modal app stop APP_ID`.
- Validation lines `{'update': ..., 'val': ...}` appear at updates 23,605, 28,326, 33,047, 37,768 and 37,772. Expected: each value is below 3.169 (the validation loss at the end of epoch 1) and lower than the one before.
- A checkpoint is saved every 20 minutes. If the run stops early (lost GPU, timeout, crash), run the step 4 command again unchanged: it resumes from the last save. Report each restart to your person.
- A line with `skipped` means an update had a non-finite gradient and was not applied; the first one of a series also saves a `nonfinite_<update>.pt` file in `mini_e1/` for diagnosis. An isolated skip is harmless. If the run stops itself with `FloatingPointError` (10 skips in a row), or the loss rises above 4, stop and report the last 50 log lines to your person. Do not restart, because a restart replays the same data and fails the same way.

### 6. Finish

The run is done when the log shows `{'update': 37772, 'val': ...}` and then `{'best': ...}`, and the app is stopped (`modal app list`). Then download:

```bash
modal volume get cinnamon-runs mini_e1/checkpoint.pt checkpoint.pt
modal volume get cinnamon-runs mini_e1/best.pt best.pt
modal volume get cinnamon-runs mini_e1/log.jsonl log.jsonl
```

Check: `checkpoint.pt` is 1,122,538,079 bytes and `best.pt` is 492,157,173 bytes.

### 7. Report to your person

Give: the final update, the last validation loss, the run time, each restart, and the paths of the 3 downloaded files. Tell them to send `checkpoint.pt` (resumes the run) and `best.pt` (the weights with the lowest validation loss) back to the run's owner.
