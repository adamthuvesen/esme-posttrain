# esme-posttrain

`esme-posttrain` adapts [Esme-214M-Base](https://github.com/adamthuvesen/esme-pretrain),
a pretrained 214M-parameter language model, for chat. It then tests what the
model learns from an arithmetic verifier. On Countdown-Lite, the model found
a shortcut that earned partial credit even when the answer was wrong.

## Post-training pipeline

All three trainers run directly on the same dense PyTorch backbone. Each
stage starts from the checkpoint or exported model produced by the previous one.

```text
Esme-214M-Base
  -> SFT:  Esme-214M-Instruct
  -> DPO:  Esme-214M-Chat
  -> GRPO: Esme-214M-RL
```

### SFT — Supervised fine-tuning

The [SFT trainer](src/esme_posttrain/sft/trainer.py) handles single-turn
instructions and multi-turn conversations in the same format. It computes
loss on every assistant reply while using the user messages as context.
The [Instruct run](run_cards/esme-214m-sft-multiturn.md) selected step 6,300
with a held-out response loss of 1.356.

### DPO — Direct preference optimization

The [DPO trainer](src/esme_posttrain/dpo/trainer.py) scores chosen and
rejected replies to the same prompt. It learns to favor the chosen reply
relative to a frozen copy of Instruct. The [Chat run](run_cards/esme-214m-chat-dpo.md)
reached 67.4% preference accuracy on 959 held-out pairs at step 600.

### GRPO — Group relative policy optimization

The [GRPO trainer](src/esme_posttrain/rl/grpo.py) implements reinforcement
learning with verifiable rewards (RLVR). For each Countdown-Lite puzzle,
it samples 16 expressions and updates the policy using each answer’s
reward minus the group mean. A KL penalty limits drift from the frozen
Chat model. The [RL study](run_cards/esme-214m-rl.md) compares verifier
rewards with random rewards and tests how partial credit changes the
range of puzzles the model solves.

## How the model exploited partial credit

**The model added all the numbers in 97.7% of samples**, even though that
worked on just 13 of 200 held-out tasks.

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
