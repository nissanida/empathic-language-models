# Data

The raw dataset is **not redistributed in this repository** for two reasons:

1. **Privacy** — it contains responses and empathy ratings collected from human
   participants, some of whom did not consent to public sharing.
2. **Size** — the working CSV/XLSX files are large and are gitignored.

This file documents the schema so the notebooks are understandable without the data,
and explains how to obtain it.

## Origin

The base dataset comes from a perceived-empathy study: participants read short personal
stories and rated responses for empathy. Each rating was collected under one of two
**conditions** — the rater was told the response came from a *human* or from an *AI*.
Knowing the source biased scores upward for the "human" condition, so the reward model
is trained on a single condition to measure empathy as objectively as possible
(see [docs/data-exploration.md](../docs/data-exploration.md)).

## Core schema (training data for the reward model)

| Column            | Type        | Description                                                            |
|-------------------|-------------|------------------------------------------------------------------------|
| `story`           | text        | The personal/emotional story shown to the rater.                       |
| `response`        | text        | A response to that story.                                              |
| `condition`       | categorical | Whether the rater believed the response was from a `human` or `AI`.    |
| `empathy_score`   | float 0–10  | Mean perceived-empathy rating (rescaled to 0–10).                      |
| `source`          | categorical | `original` (real experiment) or `synthetic` (LLM-generated, see below).|

## Model-comparison schema (`rl_ppo/model_comparison`)

Used to score the four response sources on the same stories with one reward model:

| Column          | Description                                              |
|-----------------|----------------------------------------------------------|
| `story`         | Story prompt.                                            |
| `real_response` / `real_score`   | Original human-condition response + reward score.   |
| `base_response` / `base_score`   | Base Llama-3.2-1B-Instruct (no fine-tuning).        |
| `sft_response`  / `sft_score`    | Supervised fine-tuned (LoRA) model.                 |
| `rl_response`   / `rl_score`     | PPO RL-tuned model.                                 |

These four sources map to the conditions **H / B / F / R** used in the human-evaluation
study ([human_eval/](../human_eval/)): **H**uman, **B**ase, **F**ine-tuned (SFT), **R**L.

## Synthetic oversampling data

The reward model originally regressed to the mean because low-empathy examples were rare.
Following Cloutier & Japkowicz (2023), we generated synthetic low-score responses to
rebalance the minority class. See [reward_model/](../reward_model/) and
[docs/semester-b.md](../docs/semester-b.md).

## How to obtain the data

The full dataset lives in the team's private Google Drive. Contact the authors
(see the top-level [README](../README.md)) for access.