# Post-training recipes and CLI

Start with the [CPU walkthrough](../README.md#run-the-pipeline-on-cpu).
The run cards below record the datasets, budgets, configuration, and selection
criteria for the 214M runs. Read the matching card and the
[launch rules](../AGENTS.md#red-lines) before planning a remote run.

## Stage recipes

Each stage uses the dense PyTorch backbone directly. The stages exchange
checkpoints and bundles, and share a training runtime and export writer.
The [architecture](architecture.md) describes the boundaries and the
[bundle contract](https://github.com/adamthuvesen/esme-pretrain/blob/main/docs/bundle-format.md)
defines compatibility with inference.

| Run card | Input → output | Training and evaluation |
| --- | --- | --- |
| [SFT](../run_cards/esme-214m-sft-multiturn.md) | Base → Instruct | Train on assistant turns in single- and multi-turn conversations. The selected checkpoint at step 6,300 had matched response loss 1.35637. |
| [DPO](../run_cards/esme-214m-chat-dpo.md) | Instruct → Chat | Compare chosen and rejected answers against a frozen Instruct reference. At step 600, preference accuracy was 67.4% on 959 held-out pairs. |
| [RLVR](../run_cards/esme-214m-rl.md) | Chat → RL | Use GRPO with Countdown-Lite verifier rewards and a frozen Chat reference. Compare with random rewards at the same training step. |

The [task and baseline](rlvr-countdown-lite.md), [GRPO run](rlvr-countdown-lite-grpo.md),
and [held-out transfer evaluation](rlvr-countdown-heldout-transfer.md) describe
the original experiments. For the controlled study, see the
[research report](rlvr-research-report.md), [learning curves](../assets/fig-learning-curves.svg),
and [reward comparison](../assets/fig-reward-shape-tradeoff.svg).
The learning curves and reward ablations use seeds 215–217. The placebo
comparison uses six pairs (214–219). At step 240, seed 219 accounts for the
single additional non-sum solve in the full recipe.

## Local checks

Run these commands from the repository root. The bundle check verifies the
fixture without constructing a model.

```bash
make install
uv run esme-posttrain --version
uv run esme-posttrain bundle-check --bundle-dir fixtures/tiny_bundle --json
make check
make verify
```

For code changes, consult the [package map](package-layout.md) for owners and
focused tests, and [AGENTS.md](../AGENTS.md) for the checks enforced by CI.
Launch loaders return typed settings. Keep stage-specific changes in the stage
package. Generated bundles and run reports go under the ignored `exports/`
and `artifacts/` directories.

## Rebuild a study report

The [study specification](../studies/rlvr-placebo-step240-large.json) pins its
inputs by hash. Rebuilding the [placebo report](../studies/rlvr-placebo-step240-large.report.md)
requires the original completions and receipts under `runs/`, which are absent
from a clean checkout. With those files in place, the following command
regenerates the JSON and Markdown beside the specification.

```bash
uv run esme-posttrain study-report --study studies/rlvr-placebo-step240-large.json
```

See [study reports](study-reports.md) for provenance checks, interval estimates,
and the small [fixture study](../fixtures/studies/study.json). The
[study directory](../studies/) also contains the reward and stability ablations
and the [figure data](../studies/rlvr-research-summary.json).

## Related Repositories

- [`esme-pretrain`](https://github.com/adamthuvesen/esme-pretrain) — trains
  `Esme-214M-Base` from scratch.
- [`llm-infer`](https://github.com/adamthuvesen/llm-infer) — loads, serves, and
  benchmarks exported Esme checkpoints.
- [`llm-rlvr`](https://github.com/adamthuvesen/llm-rlvr) — provides a reusable
  RLVR harness with text-to-SQL as the reference task.
- [`grpo-decomp`](https://github.com/adamthuvesen/grpo-decomp) — measures where
  GRPO gains come from, separating reliability from new capability.

The [full-lifecycle retrospective](https://github.com/adamthuvesen/esme-pretrain/blob/main/docs/retrospective.md)
connects pretraining, post-training, and inference.

## References

- Lambert et al., [_Tulu 3: Pushing Frontiers in Open Language Model Post-Training_](https://arxiv.org/abs/2411.15124), 2025.
- Chung et al., [_Scaling Instruction-Finetuned Language Models_](https://arxiv.org/abs/2210.11416), 2022.
- Rafailov et al., [_Direct Preference Optimization_](https://arxiv.org/abs/2305.18290), 2023.
- Shao et al., [_DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models_](https://arxiv.org/abs/2402.03300), 2024.
- Guo et al., [_DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning_](https://arxiv.org/abs/2501.12948), 2025.
- Wen et al., [_Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs_](https://arxiv.org/abs/2506.14245), 2025.
