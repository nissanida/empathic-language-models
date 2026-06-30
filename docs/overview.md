# Project Overview

## Goal

Train a generative language model that produces responses humans rate as **highly
empathic**, and build a **reward model** that can quantify empathy so the generator can
be optimized against it.

```
                 ┌─────────────────┐         ┌──────────────┐
   Story  ─────► │ Response Model  │ ──────► │ Reward Model │ ─────► Empathy score (0–10)
                 │  (Llama-3.2-1B) │ Response│  (RoBERTa)   │
                 └─────────────────┘         └──────────────┘
                          ▲                          │
                          │      PPO reward signal   │
                          └──────────────────────────┘
```

Two models, optimized against each other:

- **Reward model** — input: *story + response*; output: predicted empathy score (0–10).
  Metric: the interval **c** within which 90% of the data falls (smaller = sharper).
- **Response model** — input: *story*; output: an empathic response.
  Evaluated by scoring its outputs with the trained reward model, and finally by a
  human-rating study.

## Two-semester arc

| Semester | Focus | What we did |
|----------|-------|-------------|
| **A** | Baselines | Build and train a baseline reward model and a baseline generative response model. See [semester-a.md](semester-a.md). |
| **B** | Structural optimization | Diagnose the reward model's weaknesses, rebalance its training distribution via LLM oversampling, and RL-fine-tune the generator with PPO. See [semester-b.md](semester-b.md). |

## Headline results

- **Reward model** learns genuine empathy signal (not length, not keywords — see the
  null-distribution and hypothesis analyses in [model_analysis/](../model_analysis/)).
- **PPO RL** moved the generator from **7.158 → 7.206 / 10** (best checkpoint) — a
  negligible gain, and we *diagnosed why*: the reward model has no resolution inside the
  narrow band where polished responses live. The honest negative result and its root-cause
  analysis are in [rl_ppo/](../rl_ppo/) — arguably the most interesting part of the project.

## Repository map

- [reward_model/](../reward_model/) — empathy scorer + LLM oversampling to fix its distribution.
- [response_model/](../response_model/) — generative model (SFT) and accuracy evaluation.
- [model_analysis/](../model_analysis/) — hypothesis testing on the reward model (length, keywords, error structure).
- [rl_ppo/](../rl_ppo/) — PPO reinforcement-learning fine-tuning + diagnostics.
- [human_eval/](../human_eval/) — Streamlit study + Friedman analysis comparing Human/Base/SFT/RL responses.
- [data/](../data/) — data dictionary (raw data not redistributed).