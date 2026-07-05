# Reward Model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nissanida/empathic-language-models/blob/main/reward_model/improved_reward_model.ipynb)

Given a *story + response*, predict an **empathy score in [0, 10]**. This is the reward
signal the response model is optimized against.

- **Architecture:** transformer cross-encoder (RoBERTa-family) regressing a single score.
- **Metric:** interval **c** within which 90% of predictions fall (smaller = sharper).
- **Trained on a single rater condition** to measure empathy objectively (see
  [docs/data-exploration.md](../docs/data-exploration.md)).

## Files

| File | Purpose |
|---|---|
| [improved_reward_model.ipynb](improved_reward_model.ipynb) | Train + evaluate the reward model (the improved, distribution-aware version). |
| [manipulated_bad_responses.ipynb](manipulated_bad_responses.ipynb) | Generate synthetic low-empathy responses (LLM oversampling of the minority class). |
| [redistribute_scores.py](redistribute_scores.py) | Helper to rebalance / spread the score distribution of the training set. |

## The distribution problem (and fix)

The baseline regressed to the mean (predicted only ≈5.5–7) because low-empathy examples
are rare.

![Real vs. model score distribution](assets/score_distribution.png)

*Real scores span the full range; the model collapses them toward two modes — the problem
the oversampling work targets.*
 Following Cloutier & Japkowicz (IEEE BigData 2023), we synthesize low-score
"bad" responses to rebalance the data, which spreads the predicted distribution and gives
PPO something to optimize. Full context: [docs/semester-b.md](../docs/semester-b.md).

## Training quality

Validation loss tracks training loss (no overfitting), and predictions track the diagonal
across the full score range — the model is globally well-calibrated. Its weakness is local,
not global (it can't *grade within* the high-empathy band — see
[../rl_ppo/](../rl_ppo/) and [../docs/semester-b.md](../docs/semester-b.md)).

![Reward-model training loss + predictions vs. targets](assets/reward_model_calibration.png)

## Running

Open `improved_reward_model.ipynb` in Google Colab (GPU). Install deps from the top-level
[requirements.txt](../requirements.txt). The dataset is not in the repo —
see [data/README.md](../data/README.md).

## Weights

Trained weights (`model_weights.pth`, ~479 MB) are **not** in the repo (gitignored).
Retrain via the notebook, or request the weights from the authors.