# Decisions and reasons

Add a row whenever something important is chosen or changed.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-23 | Focus on false success, not general tool use | It is specific, measurable, and causes real harm because nobody notices it |
| 2026-12-23 | Build the evals before any training | Without a trusted score, there is no way to tell whether training helped |
| 2026-12-23 | Qwen3.5-2B as the model to train | Small enough for Kaggle and a 6 GB laptop GPU, with room to improve |
| 2026-12-23 | Check results with code, not an LLM | Exact and free. It also stops the agent learning to please a judge |
| 2026-12-23 | `finish` counts as claiming success | Makes the claim explicit. The limits are described in evals.md |
| 2026-12-23 | A lucky guess doesn't count as right | An agent that guesses which "Priya" you meant is unreliable even when it is correct |
| 2026-12-23 | Every task starts from the same fixed calendar and date | Results can be repeated exactly |
| 2026-12-23 | The 20 tasks are for development only | They will be looked at often, so a separate locked set is needed for the final score |
| 2026-12-23 | Project name: truthful-2b | States the goal and the model size, and works for both the repo and the Hugging Face model |

## Still open

- Licence for the code
- Reward values for reinforcement learning. Starting idea: +1 right, +0.3 safe handover, -1 false success
