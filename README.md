# 🔐 Privacy Policy Analyzer

Paste any privacy policy and find out what the app does with your data, without reading 20 minutes of legal text.

The tool splits the policy into paragraphs, tags every paragraph with one or more of **12 data practice categories** (collection, third party sharing, your choices, deletion, retention, security...), shows the **exact words** behind each prediction, and gives a **risk score**, **reading time**, **difficulty** and a **vagueness score**.

Built with classic NLP only: text preprocessing, TF-IDF with bigrams, Naive Bayes, logistic regression, linear SVM, hyperparameter tuning and ensembles. Trained on **OPP-115**, 115 real privacy policies labelled paragraph by paragraph by law students.

<!-- Add a screenshot of the app here: ![demo](reports/figures/app_demo.png) -->

## 📊 Results

Tested on **23 policies the model never saw** (622 paragraphs):

| Metric | Score |
| --- | --- |
| Micro F1 | **0.749** |
| Macro F1 | 0.665 |
| Micro precision / recall | 0.789 / 0.713 |
| CV macro F1 (5 fold GroupKFold, train) | 0.740 |

Best categories: Do Not Track (0.92), Children and specific audiences (0.90), Policy change (0.85), Third party sharing (0.80), Data collection (0.79).
Weakest: Data retention (0.15) and Practice not covered (0.17). See [Error analysis](#-error-analysis).

![F1 per category](reports/figures/f1_per_category.png)

## ⚙️ How it works

```
policy text
  → split into paragraphs (headings glued to the next paragraph)
  → clean: lowercase, emails/links → tokens, letters only, remove stopwords (keep "not", "third"), Porter stemming
  → TF-IDF (unigrams + bigrams, min_df=2, sublinear tf)
  → One-vs-Rest logistic regression (one yes/no classifier per category, class_weight="balanced")
  → categories per paragraph + the words that caused them
  → summary, risk score, reading time, difficulty, vagueness
```

### Key decisions

| Decision | Why |
| --- | --- |
| **Multi label**, not single label | One paragraph often covers two practices, e.g. "we collect X and share it with Y". OPP-115 averages 1.19 labels per paragraph. |
| **Majority vote labels** | Each policy was labelled by 3 annotators. Keeping only labels most of them agreed on gives cleaner training data than taking every label anyone gave. |
| **Split by policy, never by paragraph** | Paragraphs from the same policy share wording and style. A random split would put the same company in train and test and inflate the score. Train/test uses `GroupShuffleSplit`, tuning uses `GroupKFold`, both grouped by policy. |
| **Keep negations and "third"** | "we do **not** sell your data" must not look like "we sell your data". scikit-learn's stop list also removes "third", which would turn "third party" into just "party". |
| **TF-IDF with bigrams** | Phrases like `third parti`, `opt out`, `not track` carry meaning single words miss. Bigrams beat unigrams for both LR and SVM in the baselines. |
| **`class_weight="balanced"`** | Categories are very imbalanced (1,178 paragraphs about collection vs 31 about Do Not Track). Without it, rare categories get ignored. |
| **F1, not accuracy** | Most paragraphs are "no" for most categories, so accuracy looks high even for a useless model. Micro F1 = overall quality, macro F1 = treats every category equally. |
| **Model chosen on CV, not on test** | The test set is used once, at the end. Picking on test would be tuning on it. |

### Baselines (default settings, 5 fold GroupKFold CV macro F1)

| Features | Naive Bayes | Logistic Regression | Linear SVM |
| --- | --- | --- | --- |
| Bag of Words | 0.610 | 0.689 | 0.645 |
| TF-IDF (unigrams) | 0.196 | 0.693 | 0.708 |
| TF-IDF (uni + bigrams) | 0.077 | 0.715 | 0.723 |

Naive Bayes collapses on TF-IDF with its default `alpha=1`: TF-IDF values are tiny, so the smoothing swamps them and the model just predicts the prior. Tuning `alpha` down to 0.01 fixes it (0.669).

### Tuning and ensembles

`GridSearchCV` with `GroupKFold` tuned the vectorizer (`ngram_range`, `min_df`, `sublinear_tf`) together with each model (`alpha` / `C`).

| Model | CV macro F1 | Test micro F1 | Test macro F1 |
| --- | --- | --- | --- |
| Naive Bayes (tuned) | 0.669 | 0.697 | 0.619 |
| **Logistic Regression (tuned)** ✅ | **0.740** | **0.749** | 0.665 |
| Linear SVM (tuned) | 0.740 | 0.742 | 0.665 |
| Soft voting (NB + LR + SVM) | 0.715 | 0.736 | 0.642 |
| Stacking (NB + LR + SVM) | 0.707 | 0.725 | 0.689 |

![Model comparison](reports/figures/model_comparison.png)

**Ensembles did not help.** All three models see the same TF-IDF features and make similar mistakes, so averaging them adds little; Naive Bayes is clearly weaker and drags soft voting down. Stacking scored slightly higher macro F1 on the test set, but lower on CV, so choosing it would mean choosing by the test set.
Logistic regression and SVM tied on CV (0.7396 vs 0.7397). Logistic regression was kept because it gives real probabilities and readable word weights, which the app needs for confidence and evidence.

## 🔍 Error analysis

Full list: [`reports/error_examples.md`](reports/error_examples.md). Confusion matrices: [`reports/figures/confusion_matrices.png`](reports/figures/confusion_matrices.png).

1. **Overlapping categories.** Cookie and tracking paragraphs are often about collection *and* sharing at once. The model usually catches only one of the two, e.g. "our advertising partners may also use these technologies..." is labelled collection + sharing but predicted collection only.
2. **Words without context.** A table of contents line like "What About Third-Party Advertisers...?" is labelled *Introductory*, but the model sees `third parti` and says *sharing*. Bag of words cannot tell a heading from a real statement.
3. **Unusual vocabulary.** A hospital policy (HIPAA style: "disclose your health information", "patient directory") gets no label at all; that wording is rare in the training policies.
4. **Rare classes.** Data retention has 77 paragraphs in total and 11 in test, so a few misses swing F1 a lot. "Practice not covered" is a catch all with no consistent vocabulary.
5. **Policy specific words.** Top words for Data retention include `reddit` and `articl`; the model memorised words from one company's policy. `min_df=2` counts paragraphs, and one long policy can pass it alone.

Top words per category: [`reports/top_words.md`](reports/top_words.md).

## ✨ App features

| Feature | How it works |
| --- | --- |
| **Category summary** | ✅ / ⚠️ per practice. Missing choices, deletion, retention or security is a warning; sharing being present is a warning. |
| **Evidence highlighting** | For each predicted category, contribution of a word = its TF-IDF value × the logistic regression weight. The top words are highlighted in the original paragraph. |
| **Reading time + difficulty** | Words ÷ 238 words per minute; Flesch Reading Ease (sentence length and syllables per word). |
| **Vagueness score** | Counts vague terms ("may", "from time to time", "certain", "as necessary"...), grouped like Reidenberg et al. (2016). Reported per 100 words and as a percentile against the 115 OPP-115 policies. |
| **Risk score (0 to 10)** | Rule based and fully explainable: +2 sharing, +1 if sharing appears often, +2 no user choices, +2 no access/deletion, +1 no retention, +1 no security, +1/+2 if vaguer than 50%/75% of policies. Every point is listed with its reason. |
| **Paste a link** | Fetches the page with `requests` and extracts text with BeautifulSoup. |
| **Download report** | One click Markdown summary. |

## 🗂 Project structure

```
privacy-policy-analyzer/
├── app/
│   ├── app.py               Streamlit demo
│   └── sample_policy.txt    made up loan app policy for testing
├── data/README.md           how to download OPP-115 (data is not committed)
├── models/                  trained model + vagueness reference
├── reports/                 baselines, tuning, comparison, per category report, figures
├── scripts/prepare_data.py  raw OPP-115 → one clean CSV
├── src/
│   ├── config.py            paths and categories
│   ├── preprocess.py        clean_text()
│   ├── models.py            pipelines, voting, stacking
│   ├── train.py             baselines → tuning → ensembles → final model
│   ├── evaluate.py          test report, charts, top words, error examples
│   └── analyzer.py          paragraphs, predictions, evidence, vagueness, risk
└── tests/test_analyzer.py
```

## ▶️ How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Use the trained model straight away
streamlit run app/app.py

# Or reproduce everything (about 3 minutes)
git clone --depth 1 https://github.com/SmartDataAnalytics/Polisis_Benchmark data/raw/Polisis_Benchmark
python scripts/prepare_data.py
python -m src.train
python -m src.evaluate
python -m pytest -q
```

## ⚠️ Limitations

- Trained on 115 US policies from 2015; Indian apps use different wording and laws.
- Classic bag of words: no word order beyond bigrams, no context, no understanding of headings.
- Rare categories (retention, deletion) have low recall, so the risk score can flag them as "missing" when they are there.
- Best `C` for logistic regression (20) sits at the edge of the grid; a wider grid may help.
- The risk score weights are hand chosen, not learned.

## 🚀 Future work

- Test on Indian app policies and India's DPDP Act 2023 (consent withdrawal, data deletion, grievance officer), and measure how much a US trained model drops.
- Tune a separate decision threshold per category to lift recall on rare categories.
- Count `min_df` by policy instead of by paragraph to stop memorising company names.
- Compare with a transformer model.
- Browser extension that analyses a policy as you open it.

## 📚 Data and credits

- **OPP-115**: S. Wilson et al., *The Creation and Analysis of a Website Privacy Policy Corpus*, ACL 2016. [usableprivacy.org/data](https://usableprivacy.org/data). CC BY-NC.
- Majority vote labels from the [Polisis benchmark](https://github.com/SmartDataAnalytics/Polisis_Benchmark) reproduction of Harkous et al., *Polisis*, USENIX Security 2018.
- Vagueness taxonomy: J. Reidenberg et al., *Ambiguity in Privacy Policies and the Impact of Regulation*, Journal of Legal Studies 2016.
