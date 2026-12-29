# esme-posttrain

`esme-posttrain` implements three stages of post-training for
[Esme-214M-Base](https://github.com/adamthuvesen/esme-pretrain), a 214M-parameter
language model. It trains on example conversations, tunes the model on ranked
replies, then uses an arithmetic verifier to score answers the model generates
itself.

## Post-training pipeline

```text
Esme-214M-Base
  -> SFT:  Esme-214M-Instruct
  -> DPO:  Esme-214M-Chat
  -> GRPO: Esme-214M-RL
```

Each stage implements its own training objective directly in PyTorch. The
trainers share a dense backbone, checkpointing code, and metrics. The
[architecture guide](docs/architecture.md) shows how the selected checkpoints
move between stages and how the Chat model is exported for inference and GRPO.

### SFT — Supervised fine-tuning

The [SFT trainer](src/esme_posttrain/sft/trainer.py) uses one chat template
for single-turn instructions and multi-turn conversations. It computes loss
on every assistant reply. System and user messages provide context but
contribute no loss, so a conversation with three replies supplies three
training targets.

The [Instruct run](run_cards/esme-214m-sft-multiturn.md) mixed 85% Smol-Smoltalk
with 15% Tulu 3 instruction-following examples. Held-out response loss
determined which checkpoint to pass to DPO. The selected checkpoint at
step 6,300 had a loss of 1.356.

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

The trainer subtracts the group's mean reward from each score to determine
which answers to reinforce. A KL penalty limits drift from the frozen Chat
model. Random-reward runs provide a control for the effect of the verifier.

**Key finding.** With graded rewards, 97.9% of expressions were valid, compared
with 1.3% under random rewards. But 97.7% of samples simply added all the
numbers. Rewarding only exact answers led the model to solve a wider range
of puzzles. [Full study and reward ablations](docs/rlvr-research-report.md)

## Run the pipeline on CPU

With Python 3.14 and `uv` 0.13.5, run from the repository root.

```bash
make install
uv run esme-posttrain full-path-cpu-smoke --output-dir runs/full-path-cpu-smoke --json
```

The tiny fixture exercises training, checkpoint resume, export, reload,
generation, and scoring without remote datasets or a GPU. The 214M results above
come from separate training runs.

The [stage recipes and CLI guide](docs/post-training.md) covers run cards,
bundle checks, and the inputs needed to rebuild study reports.
