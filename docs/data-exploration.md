# Data Exploration

Cleaning and exploration done before building either model, to understand the structure
and quality of the perceived-empathy dataset.

## Cleaning

Kept only relevant columns; removed invalid samples, duplicate stories, missing values,
and non-consensual entries.

## Score distribution

Most scores cluster around **8**, with very few samples at the extremes (most responses
score 7–9). This imbalance is the root cause of the reward model regressing to the mean —
addressed in Semester B with LLM oversampling of the low-score class.

## Length

Response word-count is **bimodal**:

- a dense spike around **~20 words** (short, concise AI-style responses), and
- a wider spread between **~40 and ~120 words**.

So responses are neither fixed-length nor smoothly distributed — the reward model must
handle both short and moderately long responses without a length bias. Story length, by
contrast, shows essentially no correlation with score.

## Condition bias (human vs AI)

Even though *all* responses were AI-generated, raters told they were talking to a **human**
gave much higher scores; the **AI**-labelled condition produced most of the low scores.
Because this is a bias from knowing the source, the reward model is built on a **single
condition** so it measures empathy as objectively as possible.

## Sentence structure

- Average **~3.42 sentences** per response — responses are coherent paragraphs, not
  one-liners. Good for sentence-level embeddings / BERT-style tokenization.
- Average **noise ratio ~0.155** (share of non-dictionary tokens: punctuation, numbers,
  emojis). Low and typical of clean, grammatical text — the AI responses are formal, not
  slang or "text-speak".

## Top words

Splitting responses into high-score (8–10) and low-score (0–4) groups: high-score
responses use empathy words like **"feel"** and **"sorry"** noticeably more often.

## Story clusters

K-means over the stories themselves groups them into topical clusters, used to check how
average empathy varies by topic.