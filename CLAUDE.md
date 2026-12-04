# Korea_db: project instructions

## Where heavy compute runs
- The local Mac is a 4-core Intel i5 with no usable GPU (no MPS). A MotionBERT forward pass takes about 10 s per
  32 clips here. Model training, checkpoint scoring and other GPU-sized jobs belong on Colab. Keep local runs to
  smoke tests (`--smoke`, `--limit`) and CPU-light analysis.

## Colab jobs: use the GPU fully
Colab time is slow and costly when the GPU sits idle, so any script or command written for Colab must aim to keep
the GPU busy:
- Work in batches: no per-item or per-frame Python loops around GPU calls. Vectorise metrics and other
  post-processing over the batch (example: `training/compare_finetunes.py`, `procrustes_batched` and
  `per_clip_metrics`, which took dev scoring from 500 s to 90 s per checkpoint).
- Size the batch to GPU memory, not to the training default (scoring/inference can go well above 32), and expose
  it as a `--batch` flag so it can drop if memory runs out.
- Feed the GPU: DataLoader `num_workers` matching Colab's CPU cores (usually 2), `pin_memory=True`,
  `non_blocking=True` transfers.
- When rewriting code for speed, check that the fast version gives the same numbers as the original on a small
  subset before running it in full.
- Cache per-unit results (per checkpoint, per file) with atomic writes (write a temp file, then `os.replace`), so a
  killed or restarted run resumes without redoing or corrupting work.
- State the expected runtime, and suggest checking `nvidia-smi` utilisation during the run.

## Colab notebook gotchas
- Launch background jobs on their own `!` line: `!setsid nohup <cmd> < /dev/null > <log> 2>&1 &`. Never put
  `a && setsid nohup b &` on one line (the cell hangs), and never `cd X && ...` before it.
- In a `!` line that uses Python `{VAR}` substitution, an unknown `$k` makes IPython skip all of it: write shell
  loop variables as `$$k` there. In a line with no Python substitution (only shell variables such as `$D`), `$$`
  reaches the shell as its PID: use plain `$k`.
- Use `MyDrive` paths (no space) and quote Drive paths.
- Before relaunching a job, check it isn't already running (`pgrep -f <script>`): a job has been started twice by
  re-running a launch cell.
- Logs can contain non-text bytes: read them with `grep -a`.
- Drive web uploads lag: check a few folders with `ls` before starting a run that reads them.
