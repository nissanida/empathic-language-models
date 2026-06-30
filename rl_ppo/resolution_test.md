# Reward Model Resolution Diagnostic — Insights

## Motivation

PPO fine-tuning over the SFT empathy model gained only **+0.048** on held-out score (7.158 → 7.206/10). The gain is negligible. Before spending more GPU, we needed to find out *why* PPO stalled.

The RL pipeline is a chain:

```
reward RESOLUTION good
  → calibration useful
  → good score spread
  → reliable RL gradient
  → PPO climbs
```

**Resolution is the root.** Everything downstream depends on it. If the reward model cannot assign distinguishably different scores to responses of different quality **at the point where the policy operates** (~7/10), then:
- Every response the policy generates looks identical to the reward model
- PPO gets a flat gradient — it cannot climb
- Calibration cannot fix this (monotonic — rescales gaps, cannot create ranking that isn't there)
- KL tuning cannot fix this (signal itself is noise)

So we must test resolution *first*, specifically at the operating band.

---

## What We Tested

Two tests, both on existing data, no LLM policy loaded:

### Test 1 — Root Cause: Was the reward model ever taught to *grade* quality?

**What it checks:** the composition of reward model training data. If the data is bimodal (clearly-bad vs clearly-good, sparse middle), the model learned a good-vs-bad detector, not a fine-grained grader. Polished LLM outputs all fall in the 'good' cluster → all score ~7 → no gradient.

**Why important:** identifies the failure mechanism by construction — before even running inference.

**Method:** groupby source, describe true-score distribution, histogram.

### Test 2 (R2) — Operating-Band Compression

**What it checks:** among test-set responses the model scores ≈ 7 (the actual operating point, model_score ∈ [6.5, 7.35]), does true human quality still vary — and can the model sub-order it?

**Why this slice (model score), not true score:** PPO lives where the *model* scores ~7. Slicing by true score was the wrong filter — the model may give those responses any score. Slicing by model score tests exactly where the policy operates.

**Two measurements:**
1. **Compression ratio** — true_score std vs model_score std inside the band. If model squashes a wide true-quality range into a narrow score band, PPO sees compressed noise.
2. **Spearman(model_score, true_score) in-band** — among ≈ 7 responses, does finer model ordering agree with human truth? Low ρ = random gradient.

**Contrast with full-set Spearman** — if full-set ρ is high but in-band ρ is near zero, the problem is band-specific saturation/compression, not a globally weak model.

---

## Results

### Test 1 — Bimodal confirmed

| source | n | mean | std | range |
|--------|-----|------|-----|-------|
| human_fake | 1589 | **1.75** | 1.07 | 0–4.0 |
| original | 1618 | **6.65** | 1.91 | 0.25–9.4 |

- **35%** of training data in polished band (true ≥ 6)
- Only **11%** in mid-gap [4, 6)
- Clear bimodal: two clusters, sparse middle

**Interpretation:** The reward model was trained to separate good from bad, never to grade *within* the polished cluster. By construction, every polished response scores the same (~7). This is the root cause.

Supported by qualitative_comparison.csv: all 10 SFT/PPO responses score [6.84, 7.14], std=**0.097**.

### Test 2 (R2) — Operating-band compression

| metric | value |
|--------|-------|
| n in band [6.5, 7.35] | **159** / 321 |
| model_score std in band | **0.14** (range 6.57–7.33) |
| true_score std in band | **1.55** (range 2.75–9.40) |
| **Compression ratio** | **11.2×** |
| **Spearman in-band** | **0.054** (p=0.50) |
| Spearman full-set | **0.769** (p≈0) |

**Validity:** stored model_score vs fresh re-score Pearson r=0.989 — analysis matches loaded weights.

**Interpretation:**
- Humans rate responses the model calls "≈ 7" anywhere from **2.75 to 9.40** — a 6.6-point true range
- The model squashes that into **0.76 points** of model score → **11.2× compression**
- In-band Spearman = **0.054, p=0.50** → pure noise, not statistically significant
- Full-set Spearman = **0.769** → model is genuinely good globally; the problem is **band-specific saturation**

The contrast (0.769 → 0.054) is the proof: the model separates good from bad well, but at the operating point it is completely random.

---

## Consequences

**Resolution is BAD at the operating point.** This precisely explains the PPO stall:
- PPO pushes toward higher reward
- But in the ~7 band, higher model score ≠ higher true quality
- The gradient is noise → policy drifts randomly → negligible gain (+0.048)

**What cannot fix this:**
- **Calibration** — monotonic, cannot create ranking that isn't there. Would amplify noise 11.2× (measured compression ratio in the band). The qmap slope in the [6,8] logit band is >1, meaning calibration would amplify the already-noisy signal — not help.
- **KL tuning (Exp 1)** — loosening KL gives the policy more room to move, but more room to move *randomly* makes it worse, not better.

---

## Decision Tree

| Resolution | Resources | Action |
|---|---|---|
| **GOOD** | — | Exp 1 (loosen KL) + Exp 2 (calibrated training reward). |
| **BAD** | none | Run Exp 1 anyway (~2h GPU, free to try), report result with **disclaimer**: "RL gain gated by reward-model resolution on in-distribution model outputs." |
| **BAD** | available | **Exp 3**: retrain reward model on LLM-generated *graded* data (pairwise / ranking labels spanning the 6–9 band), re-run PPO. Highest ceiling, strongest thesis claim. |

**Current status: Resolution BAD → choose one of the three paths below.**

---

## Options Going Forward

| Option | Effort | GPU | API Cost | Fixes Resolution | Thesis Strength |
|--------|--------|-----|----------|-----------------|-----------------|
| **Exp 3 — Retrain reward model** | High | ~4h | none | Yes | Strongest |
| **Exp 1 + disclaimer** | Low | ~2h | none | No | Weakest |
| **LLM-as-judge (e.g. Gemini)** | Medium | ~2h | ~$1–5/run | Yes | Strong |

### Option 1 — Retrain Reward Model (Exp 3)
Generate (story, response) pairs spanning the full quality range using the SFT model + an LLM to produce graded variants. Train with pairwise/ranking labels ("which is more empathetic?") — ranking is what PPO needs and is easier to label reliably. Retrain the RoBERTa reward head on combined (human + LLM-graded) data. Re-run PPO. Strongest thesis claim: "reward-model resolution on in-distribution data is the bottleneck."

### Option 2 — Exp 1 + Disclaimer
Run PPO with loosened KL budget (TARGET_KL=10). Resolution stays broken so gain will be marginal. Report with explicit disclaimer: *"RL gain is gated by reward-model resolution on in-distribution model outputs; improving the reward signal is the correct lever."* Acceptable if no resources for options 1 or 3.

### Option 3 — LLM-as-Judge (Gemini API)
Use a large LLM (Gemini Flash) as the reward model during PPO. LLM-as-judge is an established RLHF technique. Gemini has genuine resolution in the 6–9 band — no training data needed. PPO calls the API to score each generated response each step (~1600+ calls per run). Main tradeoffs: API cost (~$1–5/run at Flash pricing) and added latency per step. Fastest path to fixing resolution without retraining.

---

## Thesis Contribution

Regardless of path, the finding is a strong thesis contribution:

> *"RL gains are gated by reward-model resolution on in-distribution model outputs. The reward model ranks responses globally (ρ=0.77) but is noise at the operating point (ρ=0.05), compressing 11× the true quality variation. This explains the negligible PPO gain (+0.048) and points to reward-model retraining on graded in-distribution data as the correct lever."*