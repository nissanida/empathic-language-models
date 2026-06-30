# Plan: Improving the RL (PPO) Stage Without Changing the Base Model

## 1. Problem
The PPO run improved the empathy reward only marginally over the SFT baseline:
- SFT baseline (held-out, greedy):           7.158 / 10
- Best PPO checkpoint (step 125):            7.206 / 10   (+0.048)
- Early-stopped at step 200 (patience 3/3), KL healthy throughout.

We want a larger, *honest* RL gain. Constraint: the base LLM stays
Llama-3.2-1B-Instruct (swapping models would make "RL improved generation"
unprovable — it would just be a bigger model). Levers allowed:
  (a) the RL procedure itself,
  (b) the reward model,
  (c) generating more training data with an LLM (as done before).

## 2. What we already know (from the two notebooks)
reward_model_comparison.ipynb tested 4 reward models on the test set:
    Model        MAE     c@90%
    Original     1.21    2.39     <- best on both
    KL Loss      1.42    3.20
    Deep KL      1.43    3.02
    Calibrated   1.45    2.92
The "improvements" are WORSE on accuracy. But MAE is the wrong metric for an
RL reward — PPO needs correct *ranking* and useful *gaps*, not absolute error.

ppo_empathy_training.ipynb reward path (cells 24, 26):
  score_batch()  -> RAW pre-sigmoid logit  (REWARD_USE_LOGIT=True, de-saturated)
  shape_rewards() -> degen guard -> conditional length-debias
                   -> RUNNING z-norm (mean0/std1) -> clip ±3   [TRAINING reward]
  run_heldout_eval() -> score_batch -> to_display (sigmoid*10)  [EVAL metric = the 7.158/7.206 numbers]

## 3. Key technical insight (drives the design)
The quantile-map calibration is MONOTONIC (interp1d over sorted arrays).
Consequences:
  - It can NOT change the base reward model's ranking of two responses.
    If the base model already ranks A>B, calibration keeps A>B.
  - It only RESCALES the gaps. So it faithfully *amplifies* whatever the base
    model says — right or wrong. Reliability of calibration for RL therefore
    depends entirely on whether the base reward model ranks correctly in the
    6-8 band where SFT/PPO outputs actually live.
  - Under our RUNNING z-norm, a globally-linear stretch is fully absorbed
    (divide by std cancels it). Only the NON-LINEAR / regional reshaping of
    the quantile map survives to affect PPO. So calibration helps ONLY if its
    map allocates *more relative spread to the 6-8 band* than the raw signal.
  - The current training reward is the raw LOGIT (chosen specifically to avoid
    the sigmoid ceiling). The saved qmap was fit on the sigmoid*10 scale, so
    reusing it would re-introduce the sigmoid squash we deliberately removed.

## 4. Experiments — cheapest first, each measured the SAME way
ALWAYS evaluate held-out with the ORIGINAL reward model (sigmoid*10), so every
run is comparable to the SFT 7.158 baseline regardless of the training reward.

### Exp 0 — Diagnostics (no training; do this FIRST, ~30 min)
Goal: find out WHERE the ceiling is before spending GPU.
  0a. Resolution on MODEL outputs: take qualitative_comparison.csv (SFT vs PPO
      responses already saved). Score with the original reward model. Check the
      score spread among model-generated responses in the 6-8 band — if they
      collapse to ~identical scores, the encoder lacks resolution and NO
      monotonic remap (calibration) can help.
  0b. qmap local slope in 6-8: plot d(calibrated)/d(raw) across the 0-10 range.
      If slope < 1 in 6-8, calibration COMPRESSES the band that matters (would
      hurt). If slope > 1 there, it expands it (could help).
  0c. Ranking check: on the test set, restricted to true score in [6,8],
      compute Spearman(raw_pred, true). This tells us if the band PPO operates
      in is even rank-trustworthy. (Calibration inherits this exactly.)
Decision: if 0a shows decent spread AND 0b slope>1 AND 0c Spearman is high ->
calibration is worth trying (Exp 2). If 0a collapses -> skip to Exp 3.

### Exp 1 — Loosen the KL budget (pure RL, ~2 h GPU, lowest effort)
Rationale: TARGET_KL=6 may be pinning the policy to the SFT anchor before it
can move. Give it more room.
  - Set TARGET_KL = 10 (try 12 if stable). Keep KL_ABORT_HIGH=40 guard.
  - Restart runtime, run all. Watch for collapse (abort guards handle it).
  - Success = held-out (original model) climbs clearly past 7.21 without the
    KL/empty-answer collapse pattern. Failure = revert, result stands.

### Exp 2 — Calibrated TRAINING reward, ORIGINAL eval (~2 h GPU)
Only if Exp 0 is favourable. Implementation notes that matter:
  - Refit the quantile map on the RAW LOGIT scale (logit -> true 0-10),
    NOT the saved sigmoid-scale map. This keeps the de-saturation benefit.
      raw_logit_train = score_batch(train stories, train responses)  # logits
      qmap = interp1d(np.sort(raw_logit_train), np.sort(true_10),
                      bounds_error=False, fill_value=(true_10.min(), true_10.max()))
  - In shape_rewards(): apply r = qmap(raw_logit) as the FIRST step, before
    length-debias / z-norm.
  - Because z-norm absorbs linear scale, ALSO run a variant with
    REWARD_ZNORM=False (rely on REWARD_CLIP only) so the calibrated spread
    actually reaches PPO. Compare both.
  - run_heldout_eval() stays on the ORIGINAL path (no qmap) -> comparable to
    7.158 baseline.
  - Success = original-model eval climbs past 7.21. Failure (eval drops) means
    the base model's gaps in 6-8 were noise and calibration amplified noise.

### Exp 3 — Fix the reward model's RESOLUTION via LLM-generated data (the real lever)
This is the principled fix if Exp 0 shows the encoder can't separate
model-quality responses (most likely root cause).
  Problem: the reward model was trained on HUMAN responses. SFT/PPO outputs are
  LLM-style and out-of-distribution; the model may not discriminate quality
  among them.
  Plan:
    - Reuse the existing LLM data-generation pipeline (manipulated_bad_responses
      style) to generate (story, response) pairs spanning the WHOLE quality
      range, specifically MANY high-quality (8-10) and near-miss (6.5-7.5)
      examples, using the actual SFT model + an LLM to produce graded variants.
    - Prefer PAIRWISE / ranking labels ("which response is more empathetic?")
      over absolute 0-10 scores — ranking is what PPO needs and is easier to
      label reliably. Train a Bradley-Terry / margin-ranking reward head.
    - Retrain the reward model on combined (human + LLM-graded) data.
    - Re-run PPO with the new reward model.
  Comparability caveat: a new reward model changes the eval scale. To keep the
  thesis claim clean, ALSO re-score the OLD SFT and OLD PPO checkpoints with the
  NEW reward model, and report all numbers on the new scale (and ideally a small
  human eval) so "RL > SFT" is measured on one consistent ruler.

## 5. Decision flow
  Exp 0  ->  if encoder has resolution:  Exp 1, then Exp 2
         ->  if encoder collapses 6-8:   go straight to Exp 3
  Exp 1 is free insurance regardless (one hyperparameter).
  Exp 3 is the highest-ceiling fix and the strongest thesis contribution
  ("RL gains are gated by reward-model resolution on in-distribution model
  outputs; improving the reward signal lifts the RL result").

## 6. Guardrails / things not to break
  - Never change BASE_MODEL_ID (kills the "RL improved generation" claim).
  - Always report held-out eval on a SINGLE reward model across SFT vs PPO.
  - Keep the KL abort guards on (previous run collapsed KL +49 -> -761).
  - When switching reward models (Exp 3), re-score the old checkpoints too.
  - Save each experiment to its own OUTPUT_DIR so checkpoints don't overwrite.
