# Reward-Model Analysis (Semester B, Part A)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nissanida/empathic-language-models/blob/main/model_analysis/hypotheses_analysis.ipynb)

Probing the Semester A reward model to (a) prove it learns a genuine empathy signal and
(b) find structural weaknesses worth fixing. This drove the oversampling and PPO work that
followed — see [docs/semester-b.md](../docs/semester-b.md).

## Notebooks

| Notebook | What it does |
|---|---|
| [hypotheses_analysis.ipynb](hypotheses_analysis.ipynb) | Null-distribution test + H1 (length), H2 (keyword sensitivity), H3 (error structure). |
| [length_bias_validation.ipynb](length_bias_validation.ipynb) | Quantifies length↔score correlation and the score plateau; informs the PPO length policy. |

## Findings

**Null distribution.** Shuffle the score labels, re-train, repeat. On zero-signal data the
interval c widens to ≈4 → the real model learns genuine patterns, not random scores.

**H1 — Length.** Answer-length vs score r ≈ 0.42 (story length ≈ 0, uncorrelated). Score
rises with length then **plateaus** → length is a *quality/completeness proxy*, not the
driver. Verified by feeding long-but-bad-content responses.

![Score vs response length — model and real](assets/length_scatter.png)

![Same content, varying length — score plateaus](assets/length_plateau.png)

![Mean predicted score by length group](assets/length_groups.png)


**H2 — Keywords.** Changing one word, swapping frequent words for synonyms, or shuffling
the whole response structure does **not** move the score → the model reacts to *semantic
shifts*, not keyword presence (no overfitting). No score drop in either direction.

**H3 — Error structure.** Errors are ~uniform across the score range. Geometric note: with
interval c = 2, predictions < 2 can't be underestimates and > 8 can't be overestimates
(scores are bounded [0, 10]). Empirically, higher predictions are slightly *less* accurate
(model_score > 7: 15.7% inaccurate vs < 2: 7.6%) → motivates spreading the distribution.

> The original `insights.md` referenced screenshots/plots that are reproduced by running
> the notebooks above; static images are omitted from the repo to keep it light.