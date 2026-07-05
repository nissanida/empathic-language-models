# Response Model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nissanida/empathic-language-models/blob/main/response_model/gen_response_model.ipynb)

Given a *story*, generate an **empathic response**.

- **Base:** `meta-llama/Llama-3.2-1B-Instruct`.
- **Method:** supervised fine-tuning with **LoRA** (adapter `llama32_1b_empathy_lora`).
- **Evaluation:** outputs scored by the trained [reward model](../reward_model/), plus a
  generation-accuracy check.

This SFT model is the **baseline** that the PPO RL stage ([rl_ppo/](../rl_ppo/)) starts from.

## Files

| File | Purpose |
|---|---|
| [gen_response_model.ipynb](gen_response_model.ipynb) | Fine-tune (LoRA) and generate empathic responses. |
| [gen_accuracy.ipynb](gen_accuracy.ipynb) | Evaluate generation quality / accuracy. |

## Running

Open in Google Colab (GPU). Install deps from the top-level
[requirements.txt](../requirements.txt).

**Hugging Face token:** these notebooks pull a gated Llama model from the Hub. They read a
token placeholder (`YOUR_HF_TOKEN_HERE`). **Do not paste your token into the notebook** —
add it as a Colab secret named `HF_TOKEN` (key icon in the left sidebar) and load it from
the environment.

## Weights

LoRA adapter weights (`adapter_model.safetensors`, ~43 MB) are **not** in the repo
(gitignored). Retrain via the notebook, or request them from the authors.