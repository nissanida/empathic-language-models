# Semester A — Baselines

Goal for the semester: define a working **baseline** for each of the two models.

## Data exploration

We cleaned and explored the perceived-empathy dataset: kept relevant columns, removed
invalid/duplicate/missing/non-consensual samples, and studied the score distribution and
the relationship between response length and score. Full write-up:
[data-exploration.md](data-exploration.md).

Key takeaway that shaped the design: raters who *believed* a response was human scored it
higher than identical responses labelled AI. To measure empathy objectively, the reward
model is trained on a **single condition** rather than mixing the two.

## Reward model (baseline)

- **Task:** regression — given *story + response*, predict an empathy score in **[0, 10]**.
- **Architecture:** a transformer cross-encoder (RoBERTa-family) that reads story and
  response together and regresses a single score.
- **Metric:** the interval **c** within which 90% of the data lies. We tune for a small c
  (sharper predictions).
- **Known weakness (carried into Semester B):** the baseline predicted only a narrow band
  (≈5.5–7), regressing to the mean and ignoring extreme scores, because the training data
  is heavily imbalanced toward high scores.

Notebook: [reward_model/improved_reward_model.ipynb](../reward_model/improved_reward_model.ipynb).

## Response model (baseline)

- **Task:** given a *story*, generate an empathic *response*.
- **Approach:** supervised fine-tuning (LoRA) of **Llama-3.2-1B-Instruct** on
  story→response pairs.
- **Evaluation:** outputs scored by the trained reward model; plus a generation-accuracy
  check.

Notebooks: [response_model/gen_response_model.ipynb](../response_model/gen_response_model.ipynb),
[response_model/gen_accuracy.ipynb](../response_model/gen_accuracy.ipynb).

The resulting LoRA adapter (`llama32_1b_empathy_lora`, base
`meta-llama/Llama-3.2-1B-Instruct`) is the SFT baseline that Semester B's PPO stage starts
from. Weights are not in the repo (see [model weights note](../README.md#whats-excluded)).