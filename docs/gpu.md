# Running on a GPU server by paste-in

Use this when someone with shell access to a GPU machine runs the commands by hand. The server rebuilds all
data from public sources, so nothing has to be copied over from another machine.

## 1. Preflight (changes nothing)

```bash
curl -fsSL https://raw.githubusercontent.com/gudris-ai/Quant-Project/main/scripts/gpu/check.sh | bash
```

Needs a working `nvidia-smi`, about 50 GB of free disk, Python 3.10+ with `venv`, `git`, `curl` and `tmux`.
It also checks HTTP access to GitHub, Hugging Face, SEC, Binance, Yahoo, PyPI and the PyTorch wheel index.
If the repository is private, clone it once with your own GitHub credentials, then run the scripts from
that checkout.

## 2. Setup (once, about 1–3 h, mostly downloads)

```bash
tmux new -s mf
git clone https://github.com/gudris-ai/Quant-Project.git ~/Quant-Project && cd ~/Quant-Project
SEC_USER_AGENT="Your Name you@email.com" CUDA=cu121 bash scripts/gpu/setup.sh            # add --crypto for the order-book track
```

Pick `CUDA` to match the "CUDA Version" shown by `nvidia-smi`, e.g. `cu118`, `cu121` or `cu124`. The
script stops with a clear message if PyTorch cannot see the GPU. Detach with `Ctrl-b d` and reattach with
`tmux attach -t mf`.

### Train-only setup (small servers)

On a machine with little RAM (for example 4 cores and 8 GB), skip the raw downloads and builds, and fetch the
prebuilt panels (about 0.6 GB per archive) from the private `gudris-ai/Quant-Project-data` repo instead:

```bash
CUDA=cu124 BRANCH=<branch> bash scripts/gpu/setup.sh --train-only
```

`git clone` asks for your GitHub username and a token with read access to that repo. Use a fine-grained token
limited to `Quant-Project-data` with Contents: read-only. Alternatives: `DATA_REPO=<other git URL>`, or
`PANELS=<.tar URL or local path>` for a single archive. To publish new panels:
`bash scripts/gpu/pack_panels.sh ../Quant-Project-data <name> <dirs...>`, then commit and push that repo.

Without the news archive, train on the no-news panel:
`bash scripts/gpu/run.sh configs/equity_gpu.yaml name=equity_gpu_nonews paths.processed=data/processed_nonews data.use_news=false`

## 3. One command per experiment

```bash
tmux new -s run1 'bash scripts/gpu/run.sh configs/equity_gpu.yaml; bash'
bash scripts/gpu/run.sh configs/equity_gpu.yaml name=equity_gpu_nonews model.disabled=[news]   # ablation run
bash scripts/gpu/run.sh configs/crypto.yaml train.device=cuda                               # needs --crypto setup
```

Each run trains walk-forward, then fits the baselines, writes the report and runs the test-time modality
ablation. If it is interrupted, re-running the same command resumes and skips finished folds.

## 4. Send back

Paste the contents of `runs/<name>/SUMMARY.txt`, or upload the `<name>-results.tgz` that the run prints.
The archive includes predictions, histories and the HTML report, but leaves out checkpoints.
