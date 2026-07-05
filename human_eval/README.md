# Human Evaluation Study

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nissanida/empathic-language-models/blob/main/human_eval/analysis/friedman_analysis.ipynb)

The final, ground-truth check: do *humans* rate our RL-tuned responses as more empathic?
A Streamlit app collects empathy ratings; a Friedman test analyzes them.

## The study

- **5 personal stories**, each with **4 responses** shown as A/B/C/D.
- The four responses come from four sources, randomized per story so raters can't tell
  which is which:
  - **H** — real **H**uman-condition response
  - **B** — **B**ase Llama-3.2-1B-Instruct (no fine-tuning)
  - **F** — **F**ine-tuned (SFT LoRA)
  - **R** — **R**L (PPO)
- Raters score each response **0–10** for empathy (Hebrew-language UI).
- Submissions are appended to a Google Sheet via `gspread`.

## Files

| File | Purpose |
|---|---|
| [app.py](app.py) | Streamlit rating app. |
| [stories.py](stories.py) | The 5 stories + their H/B/F/R responses (auto-generated). |
| [generate_stories.ipynb](generate_stories.ipynb) | Generates `stories.py` (runs each model over the stories). |
| [analysis/friedman_analysis.ipynb](analysis/friedman_analysis.ipynb) | Pulls results from the sheet, runs the Friedman test + post-hoc. |
| [requirements.txt](requirements.txt) | Deps for the app + analysis. |

## Status

This is the project's **ground-truth check**: does a human panel agree with the reward
model's ranking of Human / Base / SFT / RL responses? The app and the full analysis
pipeline (Friedman omnibus test → Wilcoxon signed-rank post-hoc with Bonferroni correction
→ Kendall's W effect size → per-story breakdown) are **complete and ready to run**;
rating collection is the final step. Drop the collected sheet into
[analysis/friedman_analysis.ipynb](analysis/friedman_analysis.ipynb) to produce the result.

## Setup

1. `pip install -r requirements.txt`
2. Create a Google Cloud **service account**, download its JSON key, and share the target
   results sheet with the service account's `client_email`.
3. Copy [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) to
   `.streamlit/secrets.toml` and paste the service-account fields.
   `secrets.toml` is gitignored — never commit it.
4. Set `SHEET_KEY` / `WORKSHEET_NAME` in `app.py` to your sheet.
5. `streamlit run app.py`

For the analysis notebook, place the service-account key as `service_account.json` next to
the notebook (also gitignored).

> ⚠️ **Credentials never live in this repo.** The original key and Streamlit secret used in
> the study have been removed; rotate any key that was ever committed elsewhere.