# esme-posttrain

`esme-posttrain` takes [Esme-214M-Base](https://github.com/adamthuvesen/esme-pretrain)
through supervised fine-tuning on conversations (SFT), preference tuning (DPO),
and reinforcement learning (GRPO) to test what a 214M-parameter model learns
from an arithmetic verifier.

On Countdown-Lite, GRPO learned to exploit partial credit. **The model added
all the numbers in 97.7% of samples**, even though that worked on just 13 of
200 held-out tasks.

## How the model earned partial credit

A valid expression uses every supplied number exactly once. An exact answer
also hits the target. Adding everything guarantees validity and earns extra
credit when the sum is close. On the training set, always writing the sum
would earn an average reward of 0.54 out of 1.

At step 240, we sampled 16 answers per task from each of six models
per reward condition, pairing runs by training seed.

| Output | Graded reward | Random reward |
| --- | ---: | ---: |
| Valid expression | 97.9% | 1.3% |
| Valid expression using only addition | 97.7% | 0.7% |
| Exact answer | 6.3% | 0.07% |

All six graded-reward runs solved all 13 sum targets. Of the other 187 tasks,
only one was solved, by one seed. When the verifier paid **only for exact
answers**, each of three runs solved 15–18 of those other tasks at the same
sampling budget. Partial credit made the model more reliable on a narrower
set of problems.

[Research report and ablations](docs/rlvr-research-report.md) ·
[Per-seed results](studies/rlvr-research-summary.json) ·
[Placebo comparison and confidence intervals](studies/rlvr-placebo-step240-large.report.md)

## Run the pipeline on CPU

With Python 3.14 and `uv` 0.13.5, run from the repository root.

```bash
make install
uv run esme-posttrain full-path-cpu-smoke --output-dir runs/full-path-cpu-smoke --json
```

The tiny fixture exercises training, checkpoint resume, export, reload,
generation, and scoring without remote datasets or a GPU. The 214M results above
come from separate training runs.

See the [stage recipes and CLI guide](docs/post-training.md) for run cards,
bundle checks, and report inputs, or the [architecture](docs/architecture.md)
for checkpoint handoffs.
