# Semester B — Structural Optimization

Semester B optimizes both models structurally. Three parts: **analyze** the reward model,
**rebalance** its training data, **RL-fine-tune** the generator.

## Part A — Reward-model analysis

We probed the Semester A reward model for systemic biases and to prove it learns a genuine
signal. Full notebooks in [model_analysis/](../model_analysis/); insights summarized in
[model_analysis/README.md](../model_analysis/README.md).

**Null-distribution analysis.** We shuffled the score labels, re-trained, and measured
performance over multiple iterations. On zero-signal data the model's interval (c) widened
to ≈4, confirming the real model learns genuine patterns rather than assigning scores
randomly.

**H1 — Score vs. length.** Strong correlation between long answers and high scores
(answer-length vs score r ≈ 0.42; story length is uncorrelated). We generated
same-meaning responses of varying length: the score rises then **plateaus**. Conclusion:
length is a *quality proxy* (completeness), not the driver — so no aggressive length
de-biasing is needed.

**H2 — Keyword sensitivity.** Replacing a single word, swapping frequent words for
synonyms, or shuffling the response structure did **not** move the score. The model
responds to *semantic shifts*, not specific keywords — i.e. no overfitting to trigger
words. (High-scoring responses do use more emotional words like "feel"/"sorry"; low
scorers use task-oriented words — but that's content, not keyword-matching.)

**H3 — Are errors correlated with score?** Error distribution is roughly uniform across
the score range; accuracy doesn't favor a particular band. Higher predictions are slightly
less accurate (model_score > 7: 15.7% inaccurate vs model_score < 2: 7.6%), motivating the
distribution-spreading work below.

## Part B — LLM oversampling (paper application)

**Problem:** the reward model predicted only ≈5.5–7 — it regressed to the mean because
low-empathy ("bad") examples are rare.

**Method** (Cloutier & Japkowicz, *Fine-tuned generative LLM oversampling…*, IEEE BigData
2023): use a generative LLM to synthesize minority-class samples. We generated synthetic
**low-score "bad" responses**, added them to rebalance the set, and re-trained — spreading
the predicted distribution so PPO has signal to work with.

Notebooks: [reward_model/manipulated_bad_responses.ipynb](../reward_model/manipulated_bad_responses.ipynb),
[reward_model/redistribute_scores.py](../reward_model/redistribute_scores.py).

## Part C — PPO reinforcement learning

Take the Semester A SFT model and push it with PPO, using the reward model as the reward
signal. Full, detailed write-up (config, failure-mode guards, length policy) lives in
[rl_ppo/README.md](../rl_ppo/README.md).

| Checkpoint | Held-out reward score |
|---|---|
| SFT baseline (greedy) | **7.158 / 10** |
| Best PPO checkpoint (step 125) | **7.206 / 10** (+0.048) |

![PPO training dashboard](../rl_ppo/assets/ppo_training_curves.png)

**The gain is negligible — and we diagnosed why.** All SFT/PPO outputs land at reward
score ≈ 7 (std ≈ 0.1), where the reward model has *no resolution*:

![Reward-model resolution](../rl_ppo/assets/resolution_diagnostic.png)


- In-band Spearman ρ (model_score ∈ [6.5, 7.35]) = **0.054** (noise)
- Full-set Spearman ρ = **0.769** (model is globally fine)

The reward model learned to separate good from bad (the data is bimodal: bad ≈ 1.75, good
≈ 6.65), but not to *grade within* the polished cluster.

![Reward-model training data is bimodal](../rl_ppo/assets/reward_data_bimodal.png)

So the PPO gradient is noise and
the policy drifts randomly. Calibration can't fix this — it's monotonic and can't create
ranking that isn't there. The fix is a higher-resolution reward model (retrain on graded
LLM data, or an LLM-as-judge); see [rl_ppo/resolution_test.md](../rl_ppo/resolution_test.md).

## Final check — human evaluation

We closed the loop with a human-rating study (Hebrew-language Streamlit app): raters scored
Human / Base / SFT / RL responses for empathy, analyzed with a Friedman test. See
[human_eval/](../human_eval/).