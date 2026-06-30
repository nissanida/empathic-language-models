# Training Empathic Language Models

A year-long MSc research project: train a small language model to produce responses humans
rate as **empathic**, and build a **reward model** that quantifies empathy so the generator
can be optimized against it — by supervised fine-tuning, then reinforcement learning (PPO).

The most interesting result is an honest negative one: PPO barely moved the needle, and we
*diagnosed exactly why* (the reward model has no resolution where it matters). See below.

```
                 ┌─────────────────┐          ┌──────────────┐
   Story  ─────► │ Response Model  │ ───────► │ Reward Model │ ─────► Empathy score (0–10)
                 │ Llama-3.2-1B +  │ Response │  RoBERTa     │
                 │     LoRA        │          │ cross-encoder│
                 └─────────────────┘          └──────────────┘
                          ▲                           │
                          │       PPO reward signal   │
                          └───────────────────────────┘
```

## The headline finding

PPO barely improved the reward score — and the reason is the most interesting result in the
project. The reward model was trained on **bimodal** data (clearly-bad ≈1.75, polished
≈6.65, almost nothing in between), so it learned to tell good from bad but **not to grade
within the good cluster** where all our responses live. Globally it ranks well
(Spearman 0.769); inside the operating band it's noise (Spearman 0.054). That's why the PPO
gradient is noise and the policy drifts.

![Reward-model resolution: globally fine, locally noise](rl_ppo/assets/resolution_diagnostic.png)

![PPO training dashboard](rl_ppo/assets/ppo_training_curves.png)

## Results at a glance

| Stage | Result |
|---|---|
| Reward model | Learns genuine empathy signal — **not** length, **not** keywords (proven via null-distribution + hypothesis tests). |
| Reward-model fix | LLM oversampling of rare low-empathy examples spreads its predicted distribution (paper application). |
| SFT baseline | Held-out reward score **7.158 / 10**. |
| PPO RL | Best checkpoint **7.206 / 10** (+0.048) — negligible, and **we explain why**: in-band Spearman ρ = 0.054 (noise) vs full-set 0.769. The reward model separates good-from-bad but can't grade *within* the polished cluster, so the PPO gradient is noise. |
| Human study | Streamlit rating app + Friedman test comparing Human / Base / SFT / RL responses. |

## Sample output

One story, four responses, shown blind to raters as A/B/C/D. The contrast is the point:
the **base** model over-talks and pivots to advice/questions; the **SFT** and **RL** models
stay with the person's feeling, closer to the **human** response.

> **Story:** *"…the day I moved out of my childhood home. … Standing in my empty room for the
> last time, I felt this mix of excitement for a new chapter and a deep sadness over leaving
> behind a place that had shaped so much of who I am."*

<details>
<summary><b>H — Human</b> (original experiment response)</summary>

> Packing up your childhood home must have been an incredibly bittersweet experience… I
> remember feeling that same mix of excitement and deep sadness when I left a meaningful
> place behind, so I truly understand how heavy yet significant that moment was for you.
> It's okay to feel both loss and growth simultaneously, and I'm here to support you…
</details>

<details>
<summary><b>B — Base</b> Llama-3.2-1B-Instruct (no fine-tuning)</summary>

> It's completely normal to feel a mix of emotions… It's like your heart is saying goodbye
> to a part of yourself… Remember, it's okay to take time to grieve and process your
> emotions. It's a process… **What's the first step for you in this new chapter? What's
> something you're looking forward to?**
>
> *(longer, more generic, ends by pivoting to questions)*
</details>

<details>
<summary><b>F — Fine-tuned</b> (SFT LoRA)</summary>

> I can only imagine how bittersweet that moment must have been for you, standing in your
> empty childhood home, surrounded by the memories that defined your childhood… I can sense
> the weight of those memories… and I want you to know that I'm here for you, acknowledging
> the complexity of those feelings and the beauty of the growth that comes from letting go.
</details>

<details>
<summary><b>R — RL</b> (PPO on top of SFT)</summary>

> I can only imagine how bittersweet that moment must have been for you… a place that had
> shaped you so profoundly. I can sense the weight of those memories… acknowledging the
> complexity of your emotions and the significance of that goodbye. It's okay to feel this
> way, and I'm here to support you as you navigate this new chapter in your life.
</details>

## Repository structure

```
empathic-language-models/
├── docs/              ← project write-up (read these first)
│   ├── overview.md
│   ├── semester-a.md          baselines
│   ├── semester-b.md          analysis + oversampling + PPO
│   └── data-exploration.md
├── reward_model/      ← empathy scorer + LLM oversampling
├── response_model/    ← generative model (SFT LoRA)
├── model_analysis/    ← hypothesis tests on the reward model
├── rl_ppo/            ← PPO fine-tuning + diagnostics (detailed README)
├── human_eval/        ← Streamlit study + Friedman analysis
└── data/              ← data dictionary (raw data not redistributed)
```

**Start with [docs/overview.md](docs/overview.md)**, then the per-folder READMEs.
The [rl_ppo/README.md](rl_ppo/README.md) is the deepest technical write-up (PPO config,
failure-mode guards, the resolution-limit diagnosis).

## Tech stack

Python · PyTorch · Hugging Face Transformers / PEFT (LoRA) / TRL (PPO) · scikit-learn ·
spaCy · Streamlit · gspread. Training notebooks target Google Colab (GPU).

## Setup

```bash
pip install -r requirements.txt        # reward-model / response-model / analysis notebooks
```

- The **PPO** stage needs a separate pinned env (trl 0.9.6) — see
  [rl_ppo/README.md](rl_ppo/README.md).
- The **human_eval** app has its own [requirements.txt](human_eval/requirements.txt).
- Gated models / Google Sheets need credentials supplied via Colab secrets or a local
  `secrets.toml` — **nothing secret is committed**; templates are provided.

## What's excluded

To keep this a clean, lightweight portfolio repo, the following are intentionally left out:

- **Model weights** (reward model ~479 MB, LoRA adapters ~43 MB) — gitignored; retrain via
  the notebooks or request them.
- **Raw participant data** — not redistributed for privacy; schema is in
  [data/README.md](data/README.md).
- **Credentials** (HF token, Google service-account key, Streamlit secrets) — removed;
  use the provided `.example` templates.
- **Final report PDFs and slide decks** — their content is summarized in [docs/](docs/).

## Authors

Itay Matityahu · Laura Segal · Daniel Nissani