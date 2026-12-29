# esme-posttrain

![License](https://img.shields.io/github/license/adamthuvesen/esme-posttrain) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

`esme-posttrain` adapts [Esme-214M-Base](https://github.com/adamthuvesen/esme-pretrain),
a 214M-parameter language model, for chat and arithmetic tasks. The pipeline
trains on conversations, learns from pairs of ranked replies, then uses an
arithmetic verifier to score the model’s own answers.

## Post-training pipeline

```text
Esme-214M-Base
  -> SFT:  Esme-214M-Instruct
  -> DPO:  Esme-214M-Chat
  -> GRPO: Esme-214M-RL
```

Each trainer implements its own objective in PyTorch and shares the same
dense backbone, checkpointing code, and metrics. The selected Instruct
checkpoint initializes DPO. Exporting the Chat checkpoint produces a model
bundle for both inference and GRPO.

### SFT — Supervised fine-tuning

The [SFT trainer](src/esme_posttrain/sft/trainer.py) uses one chat template
for single-turn instructions and multi-turn conversations. It computes loss
on every assistant reply, using system and user messages only as context.

The [Instruct run](run_cards/esme-214m-sft-multiturn.md) mixed 85% Smol-Smoltalk
with 15% Tulu 3 instruction-following examples. The checkpoint selected for
DPO at step 6,300 had a held-out response loss of 1.356.

### DPO — Direct preference optimization

The [DPO trainer](src/esme_posttrain/dpo/trainer.py) starts with two copies of
Instruct. One stays frozen as a reference. The other learns to favor the
chosen reply over the rejected reply for each UltraFeedback prompt. Both
models score only the reply tokens, using the same chat template as SFT.

Evaluation tracks the log probabilities of both replies separately to catch
cases where the preference margin grows even as the chosen reply becomes
less likely. The [Chat checkpoint](run_cards/esme-214m-chat-dpo.md) reached
67.4% preference accuracy on 959 held-out pairs at step 600.

### GRPO — Group relative policy optimization

The [GRPO trainer](src/esme_posttrain/rl/grpo.py) implements reinforcement
learning with verifiable rewards (RLVR). In the [Countdown-Lite run](run_cards/esme-214m-rl.md),
the model generates 16 expressions per puzzle. A verifier checks whether each
expression uses every number exactly once and reaches the target.

The trainer subtracts the group’s mean reward from each score to determine
which answers to reinforce. A KL penalty limits drift from the frozen Chat
model.

**Key finding.** With graded rewards, 97.9% of expressions were valid, compared
with 1.3% under random rewards. But 97.7% of samples simply added all the
numbers. Rewarding only exact answers led the model to solve a wider range
of puzzles. [Full study and reward ablations](docs/rlvr-research-report.md)

## Run the pipeline on CPU

From the repository root, run these commands with Python 3.14 and `uv` 0.13.5.

```bash
make install
uv run esme-posttrain full-path-cpu-smoke --output-dir runs/full-path-cpu-smoke --json
```

This smoke test uses a tiny local model to check training, checkpoint resume,
export, reload, generation, and scoring. It requires no GPU or remote datasets.
The 214M results above come from separate training runs.

## Documentation

- [Stage recipes and CLI](docs/post-training.md) — Find run cards, check a model bundle, or run local tests.
- [Architecture](docs/architecture.md) — Trace checkpoints and exported bundles across stages.
- [Study reports](docs/study-reports.md) — Check the evidence behind a result and see which files you need to rebuild it.
- [Package layout](docs/package-layout.md) — Find the code and tests for a specific change.
