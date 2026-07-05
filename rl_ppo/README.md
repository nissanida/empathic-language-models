# PPO RL Fine-Tuning — Empathy Policy

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nissanida/empathic-language-models/blob/main/rl_ppo/ppo_empathy_training.ipynb)

## What this is

Reinforcement learning loop that takes the Semester A SFT model and pushes it further
using the Semester B reward model as a reward signal.

| Component | Source |
|---|---|
| Policy (Llama-3.2-1B + LoRA) | SFT adapter from [`response_model/`](../response_model/) |
| Reward model (RoBERTa cross-encoder) | trained in [`reward_model/`](../reward_model/) (`model_weights.pth`) |
| Story corpus | see [`data/`](../data/) |
| PPO output adapter | `llama32_1b_empathy_lora_ppo/` (created at training time, gitignored) |

---

## Results

| Checkpoint | Held-out score (original reward model, sigmoid×10) |
|---|---|
| SFT baseline (greedy) | **7.158 / 10** |
| Best PPO checkpoint (step 125) | **7.206 / 10** (+0.048) |

Early stopped at step 200 (patience 3/3). KL healthy throughout. Gain is negligible.

![PPO training dashboard](assets/ppo_training_curves.png)

---

## Diagnostics — Why the gain is negligible

See `exp0_diagnostics.ipynb` and `resolution_test.md` for full analysis.

**Root cause: reward model has no resolution at the operating point.**

![Reward-model training data is bimodal](assets/reward_data_bimodal.png)

![Resolution: full-set Spearman 0.769 vs in-band 0.054](assets/resolution_diagnostic.png)

The reward model was trained on bimodal data (human_fake ≈ 1.75 mean, original ≈ 6.65 mean, sparse mid-gap). It learned to separate good from bad — not to grade within the polished cluster. All SFT/PPO outputs land at model score ≈ 7 (std = 0.097), where the reward model is noise.

Key numbers from `exp0_diagnostics.ipynb`:

| Metric | Value |
|---|---|
| In-band Spearman ρ (model_score ∈ [6.5, 7.35]) | **0.054** (p=0.50) — noise |
| Full-set Spearman ρ | **0.769** (p≈0) — model globally fine |
| True-score std in operating band | **1.55** (range 2.75–9.40) |
| Model-score std in operating band | **0.14** |
| Compression ratio | **11.2×** |

The contrast (0.769 → 0.054) is the proof: good-vs-bad detection works, in-band grading is random. PPO gradient is noise → policy drifts randomly → negligible gain.

Calibration cannot fix this (monotonic — rescales gaps, cannot create ranking that isn't there).

---

## Options Going Forward

| Option | Effort | GPU | API Cost | Fixes Resolution |
|--------|--------|-----|----------|-----------------|
| Retrain reward model on graded LLM data (Exp 3) | High | ~4h | none | Yes |
| Exp 1 (loosen KL) + disclaimer | Low | ~2h | none | No |
| LLM-as-judge (Gemini API) as reward model | Medium | ~2h | ~$1–5/run | Yes |

See `resolution_test.md` for full decision tree.

---

## Environment

This notebook uses a **pinned, separate environment** from Semester A.
Do NOT mix with the Semester A env (trl 0.26.2) — this notebook uses the trl
**classic PPO API**, which requires trl 0.9.6.

```
trl==0.9.6
transformers==4.46.3
peft==0.13.2
accelerate==0.34.2
```

Cell 1 installs everything. Run on Colab GPU (T4 sufficient for 1B model).

---

## Quick start (Colab)

1. Upload notebook to Colab (or open from Drive).
2. Edit **Cell 3** — set your `DRIVE_ROOT` path.
3. Add a Colab secret named `HF_TOKEN` (key icon in the left sidebar) with your
   Hugging Face token and grant the notebook access. **Never paste the token into
   the notebook itself.**
4. Run all cells top to bottom.

---

## Key config knobs (Cell 3)

| Variable | Default | Notes |
|---|---|---|
| `N_TRAINING_STEPS` | 400 | Upper bound; early stopping usually ends the run sooner. |
| `BATCH_SIZE` | 16 | Reduce to 8 if T4 OOM. |
| `INIT_KL_COEF` | 0.2 | Higher = stronger anchor to SFT baseline. |
| `TARGET_KL` | 6.0 | Adaptive KL target (passed as `PPOConfig(target=...)`). |
| `EVAL_EVERY` | 25 | Held-out greedy eval + checkpoint cadence. |
| `EARLY_STOP_PATIENCE` | 3 | Stop after this many evals without improvement. |
| `MIN_RESPONSE_WORDS` | 5 | Below this = degenerate response → floor penalty. |
| `LENGTH_DEBIAS_TRIGGER_R` | 0.6 | Conditional length debiasing activates above this running Pearson r. |

---

## Failure-mode guards (learned from run 1)

Run 1 collapsed to empty answers (PPO 1.59/10 vs SFT 6.94/10). Root cause:
`min_new_tokens=40` suppressed EOS during rollouts → forced tokens with ~zero
policy probability → hugely negative per-token KL → PPO exploited the KL bonus
by spiking EOS probability → empty answers at eval (KL went +49 → −761).
The current notebook prevents a repeat with:

- **No EOS suppression** — no `min_new_tokens`; too-short responses are handled
  on the reward side (fixed floor penalty, excluded from running statistics).
- **Full-softmax rollout sampling** — `top_k=0, top_p=1.0, temperature=1.0` so the
  sampling distribution matches PPO's logprobs (truncated sampling biases ratios).
- **KL abort guard** — training raises immediately if KL leaves `[-2, 40]`;
  negative KL is always a bug/exploit, never progress.
- **Step-1 sanity asserts** — LoRA weights must move AND step-1 KL ≈ 0
  (policy == reference at init; all dropout disabled to make forwards deterministic).
- **Padding self-test** — a mixed-length batch (shortest + longest prompt together)
  must generate clean responses before training starts; left-padding is re-asserted
  around every generate/step.
- **Correct KL anchor** — the SFT adapter is *merged* into the base and PPO trains a
  *fresh* LoRA adapter on top. trl 0.9.6 computes reference logprobs from the policy
  with the adapter disabled (it ignores any explicit `ref_model` when the policy is
  PEFT), so adapter-disabled == merged SFT == the correct anchor. Training the SFT
  adapter directly would have anchored KL to raw base Llama.
- **Held-out eval + early stop + best checkpoint** — 16 stories excluded from
  training, greedy-evaluated every 25 steps; the shipped adapter is the
  best-eval checkpoint, not the last step.

---

## Length bias policy

Per `model_analysis_hypo/length_bias_validation.ipynb`: corpus Pearson is
r=0.369 (model) vs r=0.326 (human), and score plateaus by ~75% of content —
the length-score correlation is mostly genuine completeness signal, not an
artifact. So there is **no always-on length shaping**:

- Primary cap: `MAX_NEW_TOKENS=120` (~90 words, at the plateau).
- Conditional debiasing: running-covariance slope subtraction activates only
  while running Pearson(length, reward) exceeds 0.6 (clear hacking signature).
- Live monitoring: per-step Pearson + length curves in the training plots.

---

## Outputs

After training, `OUTPUT_DIR` contains:

- `adapter_config.json`, `adapter_model.safetensors` — **best-checkpoint** PPO LoRA adapter.
  NOTE: this adapter is a delta on the **merged SFT base** (base Llama + Semester-A
  adapter merged), not on raw base Llama — rebuild the merge before attaching it
  (see Cell 15 of the notebook for the exact pattern).
- `best_checkpoint.json` — best step, best/baseline held-out scores
- `checkpoint_step_*/` — periodic checkpoints incl. `training_logs.json`
  (full curves + reward-normalizer/debiaser state for exact resume)
- `ppo_training_curves.png` — train/eval reward, KL, length, hack-detection, degenerate-rate plots
- `qualitative_comparison.csv` — SFT vs PPO responses on 5 held-out stories

---

## Swapping the reward model

To plug in an improved reward model (Exp 3 or LLM-as-judge):
1. Update `REWARD_WEIGHTS` and `REWARD_BASE` in Cell 3.
2. Replace the `EmpathyRewardModel` class in Cell 5 with the new architecture.
3. Everything else stays the same.

When switching reward models, re-score old SFT and PPO checkpoints with the new
model so all numbers are on one consistent ruler.