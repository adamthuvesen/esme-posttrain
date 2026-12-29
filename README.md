# esme-posttrain

Esme is a 214M-parameter language model trained from scratch in
[`esme-pretrain`](https://github.com/adamthuvesen/esme-pretrain). This repository
adapts the base model for chat, then tests what the chat model learns from
an arithmetic verifier. All three stages use the same dense PyTorch backbone.

```text
Esme-214M-Base
  -> SFT:  Esme-214M-Instruct
  -> DPO:  Esme-214M-Chat
  -> RLVR: Esme-214M-RL
```

- **[Supervised fine-tuning (SFT)](run_cards/esme-214m-sft-multiturn.md)**
  trains the model to predict assistant replies in single- and multi-turn
  conversations. Held-out response loss determines which checkpoint moves on.
- **[Direct preference optimization (DPO)](run_cards/esme-214m-chat-dpo.md)**
  trains on pairs of chosen and rejected replies using a frozen copy of
  Instruct as the reference. The selected checkpoint reached 67.4% preference
  accuracy on 959 held-out pairs.
- **[Reinforcement learning with verifiable rewards (RLVR)](run_cards/esme-214m-rl.md)**
  starts from the exported Chat model. GRPO samples multiple answers to each
  Countdown-Lite puzzle and updates the model using their relative rewards.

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
