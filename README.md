# 🥗 Cuisine-Allergo

### EU Allergen Detection Using Natural Language Processing

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white) ![NLP](https://img.shields.io/badge/NLP-Multi--Label%20Classification-purple) ![Models](https://img.shields.io/badge/Models-TF--IDF%20%7C%20DistilBERT%20%7C%20Zero--shot%20LLM-orange) ![Demo](https://img.shields.io/badge/Demo-Streamlit-red)

Cuisine-Allergo is an NLP project that predicts the **14 EU-regulated allergens** from the text of a dish: its name and its ingredient list. It compares three approaches on the same data and with the same scoring code:

1. a classical baseline (TF-IDF + Logistic Regression),
2. a fine-tuned Transformer (DistilBERT),
3. a zero-shot large language model (no training on our data).

> ⚠️ **Research demo only.** Predictions can be wrong. Nothing in this project may be used to decide whether a dish is safe for a person with an allergy.

> ⚠️ **A note about the data:** The dataset is RecipeNLG-derived recipe data adapted for restaurant-style use, not verified restaurant menus. It has no separate description field, so the ablation compares **title only** with **title plus ingredients**. This limits how well results may apply to actual restaurant menus.

📄 [**Project report**](./reports/Cuisine-Allergo_Final_Report.docx) · 📊 [**Presentation slides**](./reports/Cuisine-Allergo_Final_Presentation.pdf) · 🎥 [**Demo video**](./Demo-Video.mp4)

---

## 👥 Team

| Member | Role |
|---|---|
| Amisha | Data pipeline, EDA, preprocessing, TF-IDF baseline |
| Abdullah | Fine-tuned Transformer (DistilBERT) and ablation study |
| Shreya | Shared evaluation, error analysis, zero-shot LLM benchmark, demo |

---

## 📌 Contents

- [The Problem](#-the-problem)
- [Problem Statement](#-problem-statement)
- [Results at a Glance](#-results-at-a-glance)
- [Dataset](#-dataset)
- [Data Exploration](#-data-exploration)
- [Preprocessing](#-preprocessing)
- [Model 1: TF-IDF Baseline](#-model-1-tf-idf-baseline)
- [Model 2: Fine-tuned Transformer (DistilBERT) and Ablation](#-model-2-fine-tuned-transformer-distilbert-and-ablation)
- [Model 3: Zero-shot LLM](#-model-3-zero-shot-llm)
- [Evaluation](#-evaluation)
- [Error Analysis](#-error-analysis)
- [Final Model Choice](#️-final-model-choice)
- [Demo App](#-demo-app)
- [Requirements](#-requirements)
- [Setup and Usage](#-setup-and-usage)
- [Reproducibility](#-reproducibility)
- [Repository Structure](#-repository-structure)
- [Limitations and Biases](#-limitations-and-biases)
- [Project Status](#-project-status)
- [Sources](#-sources)

---

## 🎯 The Problem

Food allergies can cause severe reactions, and people with allergies depend on accurate information about what a dish contains. In the European Union, [Regulation (EU) No 1169/2011](https://eur-lex.europa.eu/eli/reg/2011/1169/oj) requires food businesses to tell customers when a dish contains any of 14 listed allergens.

In practice this information is written by hand, dish by dish. Allergens are easy to overlook because many of them are hidden inside other ingredients:

- Worcestershire sauce contains anchovies (**fish**).
- Soy sauce is normally brewed with wheat (**gluten**).
- Wine, vinegar and dried fruit contain **sulphites**.
- Curry paste often contains shrimp paste (**crustaceans**).

This project asks whether an NLP model can read a dish and flag its allergens automatically, as a tool that prompts a human check.

## 📝 Problem Statement

**Input:** the text of a dish: its title, and optionally its ingredient list.

**Output:** for each of the 14 EU allergens, a yes/no answer (and a confidence score where the model provides one).

| # | Allergen | # | Allergen |
|---:|---|---:|---|
| 1 | Gluten | 8 | Nuts |
| 2 | Crustaceans | 9 | Celery |
| 3 | Eggs | 10 | Mustard |
| 4 | Fish | 11 | Sesame |
| 5 | Peanuts | 12 | Sulphites |
| 6 | Soybeans | 13 | Lupin |
| 7 | Milk | 14 | Molluscs |

**Task type:** a dish can contain several allergens at once, or none, so this is **multi-label text classification**: 14 independent yes/no decisions per dish.

**Questions the project answers:**

1. How well does a simple word-count model do, and what does it get wrong?
2. Does a fine-tuned Transformer do better, and at what cost in size and speed?
3. Can a large language model do the task with no training at all?
4. How much do the ingredients matter compared with the dish name alone?

**What counts as a good model:** in food safety, a **missed allergen** (false negative) can harm someone, while a **false alarm** (false positive) only makes a dish look riskier than it is. We therefore care most about **recall**, and report **macro F1** as the main single number, because it weights all 14 allergens equally and does not let the common ones (gluten, milk) hide the rare ones.

---

## 🏆 Results at a Glance

All rows are produced by the same script, [`src/evaluate.py`](./src/evaluate.py), and stored in [`reports/results_table.csv`](./reports/results_table.csv).

### Full test set (5,564 dishes)

| Model | Macro precision | Macro recall | Macro F1 | Micro F1 | ROC-AUC | All 14 correct | Time per dish | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9186 | 0.9356 | 0.9200 | 0.9425 | 0.9940 | 76.0% | 0.11 ms (laptop CPU) | 3.67 MB |
| TF-IDF, cleaned ingredients only ([different input](#ingredients-only-baseline)) | 0.9457 | 0.9779 | 0.9613 | 0.9544 | 0.9963 | 80.3% | 0.04 ms (CPU) | 3.68 MB |
| **Fine-tuned DistilBERT** | **0.9618** | **0.9817** | **0.9713** | **0.9687** | **0.9972** | **86.7%** | 5.15 ms (Colab T4 GPU) | 256.36 MB |

### Same 500 dishes for all three models

The zero-shot LLM runs through a rate-limited API, so it was scored on a stratified sample of 500 test dishes. The other two models were scored again on exactly those 500 dishes, so the three rows are directly comparable.

| Model | Macro precision | Macro recall | Macro F1 | Micro F1 | All 14 correct | Time per dish |
|---|---:|---:|---:|---:|---:|---:|
| **Fine-tuned DistilBERT** | **0.9553** | **0.9833** | **0.9684** | **0.9631** | **85.8%** | 5.15 ms (Colab T4 GPU) |
| TF-IDF + Logistic Regression | 0.9168 | 0.9425 | 0.9220 | 0.9405 | 76.0% | 0.14 ms (laptop CPU) |
| Zero-shot LLM (`openai/gpt-oss-120b`) | 0.8273 | 0.8018 | 0.7991 | 0.8928 | 63.4% | 159.7 ms (API) |

### What the numbers say

- **The fine-tuned Transformer is the best model** on the shared `full_text` input. Its macro recall of 0.98 means it misses about 1 in 50 allergen occurrences on average over the allergens; the baseline, at 0.94, misses about 1 in 16.
- **The simple baseline is a strong second.** It is about 70 times smaller than the Transformer and runs in a fraction of a millisecond on a laptop.
- **Input quality matters for the simple model.** Trained on the cleaned ingredient list alone, TF-IDF reaches a macro F1 of 0.961, within 0.010 of the Transformer on title and ingredients.
- **The zero-shot LLM comes last**, and is roughly a thousand times slower per dish than the baseline. Most of its gap comes from one allergen: it finds only 17 of 87 sulphite dishes, because the dataset labels wine, vinegar and dried fruit as sulphites and the LLM mostly does not.
- **Ingredients matter far more than the model.** With the dish title only, the Transformer's macro F1 drops from 0.971 to 0.549 (see the [ablation](#ablation-title-only-vs-title--ingredients)).

Time per dish was measured on three different machines (laptop CPU, Colab GPU, remote API), so compare speeds in order of magnitude only. On a laptop CPU the Transformer needs roughly 80 ms per dish (measured informally on a handful of dishes).

---

## 📊 Dataset

The project uses the public Hugging Face dataset:

[omerfsahan/Restaurant_Menu_Ingredient_EU_Allergen_Dataset](https://huggingface.co/datasets/omerfsahan/Restaurant_Menu_Ingredient_EU_Allergen_Dataset)

| Property | Details |
|---|---|
| Total records | 55,638 (pinned Hugging Face revision `179fafa1f0f6d022fe4dd86ba1b60fd56c4e7ffa`) |
| Input | Recipe titles and ingredient lists |
| Target labels | 14 allergens |
| Label column | `allergens_primary` |
| Manual sample | 20 recipes |

Source labels are normalized before training:

- `soy` → `soybeans`
- `tree_nuts` → `nuts`

### Data splitting

The data is split using iterative multi-label stratification with a fixed random seed (`42`). Ordinary random splitting could leave a rare allergen out of the validation or test set; iterative stratification keeps each allergen's share similar in all three splits.

| Split | Percentage | Records | Used for |
|---|---:|---:|---|
| Training | 80% | 44,510 | Fitting the models |
| Validation | 10% | 5,564 | Choosing thresholds and the best checkpoint |
| Testing | 10% | 5,564 | Final scores only |
| **Total** | **100%** | **55,638** | |

Raw data and processed splits are stored locally and excluded from Git. They are recreated by the download script. A tiny example file, [`data/sample_menus.csv`](./data/sample_menus.csv), is kept in Git.

---

## 🔎 Data Exploration

The exploratory analysis is available in [`notebooks/01_eda.ipynb`](./notebooks/01_eda.ipynb).

It covers:

- Allergen distribution and label imbalance
- Allergen co-occurrence
- Text length distributions
- Frequent words and n-grams
- Language detection
- Missing values and duplicate records

### Key findings

- **Label imbalance:** Gluten is the most common allergen, with 27,909 training examples. Lupin has 18 positives in the pinned source dataset (14 train, 2 validation, 2 test), so test performance for Lupin is highly uncertain.
- **Language:** In a seeded sample of 1,000 training records, 992 were identified as English, 6 as Italian and 2 as other languages. This is why an English model (`distilbert-base-uncased`) was chosen for Model 2.
- **Duplicates:** No exact duplicate title-and-ingredient records were found.
- **Missing data:** 18 records have no source link.
- **Manual label check:** All 20 reviewed recipes matched the source labels after alias normalization.

The manual check is available in [`reports/annotation_audit_sample.csv`](./reports/annotation_audit_sample.csv). This is a small sample and does not confirm that all ingredient lists are complete.

### EDA Figures

**Allergen distribution**

![Allergen distribution](./reports/figures/allergen_distribution.png)

**Allergen co-occurrence**

![Allergen co-occurrence](./reports/figures/allergen_cooccurrence.png)

**Text length distribution**

![Text length distribution](./reports/figures/text_length_distribution.png)

---

## 🧹 Preprocessing

Text cleaning and preparation are handled in [`src/preprocess.py`](./src/preprocess.py). It lower-cases and cleans the text and writes one Parquet file per split to `data/processed/`.

Three text inputs are created:

| Input | Content | Example |
|---|---|---|
| `full_text` | Recipe title and ingredients | `herbed rice \| ingredients: medium onion, chopped, margarine, ...` |
| `menu_only_text` | Recipe title only | `herbed rice` |
| `ingredients_only_text` | The dataset's cleaned ingredient names, without the title | `onion, margarine, ...` |

Each file also has 14 label columns (one per allergen, 0 or 1). The code supports a description field if one becomes available; the current dataset does not contain one.

All three models use `full_text` for the main comparison. `menu_only_text` is used for the Transformer ablation, and `ingredients_only_text` for an extra baseline run.

---

## 🤖 Model 1: TF-IDF Baseline

Code: [`src/baseline.py`](./src/baseline.py)

**How it works.** TF-IDF turns each dish into a list of numbers, one per word or word pair, that is high when the word is frequent in this dish and rare elsewhere. One Logistic Regression classifier per allergen (One-vs-Rest) then learns a weight for every word. The model has no notion of word order or context: it adds up evidence word by word.

### Model configuration

- Unigrams and bigrams
- Maximum of 25,000 features
- Balanced class weights
- Random seed: `42`
- Individual decision thresholds tuned on the validation set to balance recall and F1
- Top 10 positive terms extracted for each allergen

### 📈 Test results

| Metric | Shared evaluation (`src/evaluate.py`) | Original training run (`reports/baseline_metrics.json`) |
|---|---:|---:|
| Macro Precision | 0.9186 | 0.9166 |
| Macro Recall | 0.9356 | 0.9354 |
| Macro F1 | 0.9200 | 0.9188 |
| Micro F1 | 0.9425 | 0.9416 |
| Time per recipe | 0.11 ms | 0.074 ms |
| Model size | 3.67 MB | 3.58 MB |

> **Why two columns?** The baseline was trained twice, on two different machines, with the same code, seed and test set. The scores differ in the third decimal. The most likely cause is a difference in library versions between the two machines (see [Requirements](#-requirements)); this was not investigated further. The comparison tables in this README use the shared-evaluation column, because those numbers were produced on the same machine and by the same script as the other models' rows.

Detailed reports:

- [Overall metrics](./reports/baseline_metrics.json) (original run)
- [Per-allergen results](./reports/baseline_per_class.csv) (original run) and [`reports/tfidf_logreg_per_class.csv`](./reports/tfidf_logreg_per_class.csv) (shared evaluation)
- [Top 10 terms per allergen](./reports/baseline_top_words.csv)

> **Note:** Lupin has only 2 positive examples in the test set. Its F1-score of 0.6667 is therefore not a reliable measure of performance.

Prediction time includes text vectorization and model prediction on the machine used for the experiment. Results may vary across hardware.

### Ingredients-only baseline

The same TF-IDF and Logistic Regression setup, trained on `ingredients_only_text`:

| Input (full test set) | Macro precision | Macro recall | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|
| Title + ingredients | 0.9186 | 0.9356 | 0.9200 | 0.9425 |
| Cleaned ingredients only | 0.9457 | 0.9779 | 0.9613 | 0.9544 |

This run changes two things at once (no title, and a cleaner ingredient column), so it does not show which one produced the gain. The Transformer was not trained on this input.

```bash
python -m src.baseline --text-col ingredients_only_text
```

Results: [metrics](./reports/ingredients_only_baseline_metrics.json), [per allergen](./reports/tfidf_ingredients_only_per_class.csv), [top terms](./reports/ingredients_only_baseline_top_words.csv). This run used scikit-learn 1.9.1 rather than the pinned 1.5.2.

---

## 🧠 Model 2: Fine-tuned Transformer (DistilBERT) and Ablation

Code: [`src/train_transformer.py`](./src/train_transformer.py)

`src/train_transformer.py` trains a 14-label `distilbert-base-uncased` model with `BCEWithLogitsLoss` and per-class positive weights computed from the training split. It selects a checkpoint using validation loss and calibrates per-class thresholds on validation data using recall-oriented F2. It evaluates once on the held-out test split.

**How it differs from the baseline.** DistilBERT reads the whole text and represents each word in the context of the words around it, so it can in principle tell "egg salad" from "vegan egg salad". It starts from a model pre-trained on general English and is then fine-tuned on our 44,510 training dishes.

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Epochs | 3 (early-stopping patience 2) |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Maximum length | 256 tokens |
| Loss | Binary cross-entropy with per-class positive weights |
| Thresholds | One per allergen, tuned on validation with F2 |
| Seed | 42 |

The executed notebook [`notebooks/02_transformer_ablation_colab_executed.ipynb`](./notebooks/02_transformer_ablation_colab_executed.ipynb) contains the Colab workflow, saved training outputs, and the final comparison. It is the notebook to open when reviewing or rerunning the Transformer work.

### Pre-trained model weights (no retraining required)

Because the fine-tuned DistilBERT weights are too large for Git (~256 MB per run), both trained models and their full run artifacts (weights, tokenizer, calibrated thresholds, per-class metrics, test predictions, and training histories) are shared in Google Drive:

**[Download `transformer_runs` from Google Drive](https://drive.google.com/drive/folders/1exXcmF574hzX9qfgR707LAvNSViyx-yo?usp=sharing)**

You **do not** need to rerun Colab training to evaluate the Transformer, inspect its per-class results, or use it in the Streamlit demo. Download the folder directly from the link above, or pull it in Python with `gdown`:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1exXcmF574hzX9qfgR707LAvNSViyx-yo?usp=sharing" -O ./models/transformer_runs
```

The evaluation script, the error-analysis notebook and the demo app expect the full-text run at `models/transformer_full_text`. Copy it there once:

```powershell
Copy-Item -Recurse models/transformer_runs/transformer_full_text models/transformer_full_text
```

Each run folder contains:

| File | Content |
|---|---|
| `model/` | Weights (`model.safetensors`), tokenizer and `config.json` |
| `thresholds.json` | The 14 allergen names and their calibrated thresholds |
| `test_probabilities.npy` | The model's confidence for every test dish and allergen |
| `test_labels.npy` | The true labels of the test set, in the same order |
| `metrics.json`, `per_class_metrics.csv`, `training_history.csv` | Scores and losses from the training run |

Everything under `models/` is excluded from Git.

### Reproducing the training in Google Colab

The full DistilBERT ablation was run in Google Colab using a **T4 GPU**. Transformer training over the dataset is computationally intensive; the notebook checks that CUDA is available and stops if no GPU is attached. In Colab, select **Runtime → Change runtime type → T4 GPU**, reconnect, then run the notebook cells from top to bottom.

When the first cell's file picker asks you to choose files, select these two Python scripts from the project checkout:

- `src/train_transformer.py` — trains/evaluates the multi-label Transformer and writes the metrics and model artifacts.
- `data/download_data.py` — downloads the pinned dataset and reproducibly creates the train/validation/test splits.

Select both files together if the picker allows it. The notebook clones the GitHub project, replaces those two scripts with the uploaded copies, installs its required packages, downloads the data, preprocesses it, and trains both `full_text` and `menu_only_text`. **You do not need to upload the notebook, dataset files, split files, or model weights.** If the upload control says it is only available in the current browser session, rerun the first code cell to create a fresh file picker; this is expected after reconnecting or opening a new Colab session. The notebook saves run artifacts to Google Drive and offers a results ZIP; it does not upload weights to Hugging Face Hub.

To rerun an individual experiment from a prepared local environment instead:

```powershell
python -m src.train_transformer --text-column full_text
python -m src.train_transformer --text-column menu_only_text
```

Each run saves validation thresholds, training history, per-class and aggregate metrics, test predictions, and split SHA-256 hashes under `models/transformer_<text-column>/`. The full-text training curve is saved to `reports/figures/training_curves.png`; the title-only curve is saved to `reports/figures/training_curves_menu_only.png`. Do not commit model weights.

### Ablation: title only vs. title + ingredients

The current dataset has no description field. Therefore, the ablation compares **dish title only** (`menu_only_text`) with **dish title plus ingredients** (`full_text`); it is not description-only versus full restaurant-menu text. Describe the data as recipe data used as a restaurant-style proxy, not verified restaurant menus.

Both experiments used the same 5,564-record test split and per-class thresholds calibrated on validation data using F2. The notebook verified that the train, validation, and test file hashes match between runs.

| Input | Macro precision | Macro recall | Macro F1 | Micro F1 | Inference ms/recipe | Model size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Title + ingredients (`full_text`) | 0.9618 | 0.9817 | 0.9713 | 0.9687 | 5.1513 | 256.36 |
| Title only (`menu_only_text`) | 0.4481 | 0.7456 | 0.5493 | 0.6646 | 0.5271 | 256.36 |

Adding ingredients improved macro F1 by **0.4220** and macro recall by **0.2361** on this test split. Full-text train/validation BCE losses by epoch were 0.6239/0.3788, 0.2645/0.1057, and 0.1608/0.0920. Title-only losses were 0.8906/0.6566, 0.6351/0.6043, and 0.5613/0.6056; the best validation-loss checkpoint was therefore epoch 2 for title-only. Model files, per-class metrics, thresholds, training histories, and curves were backed up under `My Drive/Cuisine-Allergo/transformer_runs/`.

### Training curves

The full-text model's training and validation losses both decreased across all three epochs, indicating continued improvement on the validation data during training.

![Full-text Transformer training and validation loss](./reports/figures/training_curves.png)

For the title-only model, validation loss was lowest at epoch 2 and rose slightly at epoch 3 while training loss continued to fall. The epoch 2 checkpoint was selected based on validation loss.

![Title-only Transformer training and validation loss](./reports/figures/training_curves_menu_only.png)

The [aggregate results](./reports/transformer_comparison.csv) and [epoch losses](./reports/transformer_training_history.csv) are in the repository, along with the two training curves in `reports/figures/`. Per-allergen results from the shared evaluation are in [`reports/distilbert_finetuned_per_class.csv`](./reports/distilbert_finetuned_per_class.csv). Model files, thresholds and predictions are in the Google Drive backup.

These are results on a recipe dataset whose labels are tied to the listed ingredients. The full-text score reflects explicit ingredient evidence and must not be presented as proof that the model can infer undisclosed allergens from dish names or guarantee food safety. Lupin has only two positive test recipes, so its per-class score is especially uncertain.

---

## 💬 Model 3: Zero-shot LLM

Code: [`src/llm_zeroshot.py`](./src/llm_zeroshot.py)

**Idea.** Ask a large, general-purpose language model which allergens a dish contains, with **no training on our data and no examples** ("zero-shot"). This tests whether fine-tuning is needed at all.

| Setting | Value |
|---|---|
| Provider | [Groq](https://console.groq.com) (OpenAI-compatible API, free tier) |
| Model | `openai/gpt-oss-120b` |
| Prompt | The 14 allergens with a short definition of each, and the required reply format |
| Reply format | JSON: `{"dishes": [{"id": 1, "allergens": ["milk", "eggs"]}, ...]}` |
| Temperature / seed | 0 / 42, to make replies as repeatable as possible |
| Batching | 10 dishes per request (the free tier allows about 100 requests per day) |
| Input | `full_text`, the same text the other models see |

**The 500-dish sample.** Sending all 5,564 test dishes was not possible within the free tier, so the script draws a sample of 500 test dishes with iterative stratification (seed 42), keeping each allergen's share and the share of allergen-free dishes close to the full test set. Both lupin dishes are included on purpose; otherwise the sample would contain none. The chosen row positions are saved in [`data/llm_subset_ids.json`](./data/llm_subset_ids.json), so every model is scored on the same 500 dishes.

**Robustness.** Replies are parsed into the 14 labels, including common alternative spellings ("soy" → soybeans, "dairy" → milk). Each answer is cached on disk as soon as it arrives, so an interrupted run continues where it stopped. The script waits and retries when the API reports a rate limit.

**The run.** 50 requests, 84,749 tokens in total (about 169 per dish), and all 500 dishes were answered. The predictions are saved in [`reports/llm_zeroshot_predictions.csv`](./reports/llm_zeroshot_predictions.csv), so the results can be checked without an API key.

| Result (500 dishes) | Value |
|---|---:|
| Macro precision | 0.8273 |
| Macro recall | 0.8018 |
| Macro F1 | 0.7991 |
| Micro F1 | 0.8928 |
| Time per dish | 159.7 ms |

The LLM is close to the trained models on eggs, milk, soybeans and fish, with no training. It collapses on **sulphites** (recall 0.20) and finds neither lupin dish. Per-allergen results: [`reports/llm_zeroshot_openai-gpt-oss-120b_per_class.csv`](./reports/llm_zeroshot_openai-gpt-oss-120b_per_class.csv).

The LLM answers yes or no and gives no confidence score, so it has no ROC-AUC. A hosted model can also change over time, so a rerun may not reproduce these numbers exactly.

---

## ⚖️ Final Model Choice

The demo uses the **fine-tuned DistilBERT**, which has the best scores on the shared input and misses 235 allergens on the test set, against 394 for TF-IDF. The price is a model about 70 times larger, a GPU for training and less direct interpretability.

**TF-IDF on cleaned ingredients** is a strong lightweight alternative when a clean ingredient list is available: it is small, fast, trains without a GPU, and its word weights can be inspected.

---

## 📏 Evaluation

Code: [`src/evaluate.py`](./src/evaluate.py)

Every model is scored by the same function, `evaluate_model`, on the same test data. This is what makes the comparison fair.

| Metric | Meaning |
|---|---|
| Precision | Of the allergens the model flagged, the share that were really there |
| Recall | Of the allergens really there, the share the model found. **The most important metric for food safety.** |
| F1 | A single score that balances precision and recall |
| Macro average | Average over the 14 allergens, each counting equally |
| Micro average | Computed over all answers together; dominated by the common allergens |
| ROC-AUC | How well the confidence scores rank dishes, independent of any threshold |
| Exact match | Share of dishes where all 14 answers are correct |
| Time per dish | Prediction time divided by the number of dishes |

For each allergen the script also saves the confusion counts: correctly flagged (`tp`), false alarms (`fp`), misses (`fn`) and correctly left out (`tn`).

**Thresholds.** The two trained models output a confidence between 0 and 1 for each allergen. A threshold per allergen turns it into yes or no. Thresholds were tuned on the **validation** set (never the test set), with recall in mind: balancing recall and F1 for the baseline, and maximising the recall-weighted F2 score for the Transformer.

**Outputs.**

- [`reports/results_table.csv`](./reports/results_table.csv): one row per model and test set.
- `reports/<model>_per_class.csv`: per-allergen precision, recall, F1, ROC-AUC and confusion counts.

Rerunning the script replaces a model's existing row, so the table never contains duplicates.

**How the Transformer is scored.** Its training run saved its test-set probabilities. `evaluate.py` scores those saved files instead of running the model again, so no GPU is needed, and it first checks that the saved labels are identical to our test set.

---

## 🔬 Error Analysis

Notebook: [`notebooks/03_eval_and_error_analysis.ipynb`](./notebooks/03_eval_and_error_analysis.ipynb) (executed, outputs included)

The notebook contains the comparison table, per-allergen results, a confusion matrix per allergen and model, 16 concrete error examples with explanations, and a discussion of limits and biases.

**Per-allergen recall and F1 (same 500 dishes)**

![Per-allergen comparison](./reports/figures/per_allergen_comparison.png)

**Error rates per allergen (same 500 dishes)**

![Error rate heatmap](./reports/figures/error_rate_heatmap.png)

**What is really in the dish when the baseline raises a false alarm (full test set)**

![Allergen confusion heatmap](./reports/figures/allergen_confusion_heatmap.png)

### Main findings

- **The Transformer makes about half as many wrong answers as the baseline** on the full test set: 847 against 1,578, out of 77,896 yes/no answers. It fixes 1,066 of the baseline's errors and introduces 335 new ones.
- **Keyword traps hurt the baseline.** "Vegan egg salad" is flagged as eggs with a confidence of 0.88, because the model counts the word "egg". The Transformer gives 0.01.
- **The Transformer does not fix every keyword trap.** *Vegetarian* Worcestershire sauce still gives fish, and *soy flour* still gives gluten, for both trained models. Context is only learned where the training data contains enough exceptions.
- **Thresholds cause errors in both directions.** The Transformer's gluten threshold is 0.18, so weak evidence triggers false alarms; its crustacean threshold is 0.97, so it misses more crustaceans than the baseline (18 against 8).
- **The baseline's false alarms are mostly plausible.** It flags allergens that usually travel together, for example peanuts when it sees sesame and soy sauce.
- **The LLM follows its own knowledge, not the dataset's conventions.** The dataset labels raisins, wine and vinegar as sulphites, and soy sauce as gluten. The LLM often disagrees, which counts as an error here even where its answer is defensible.
- **Lupin is barely learnable.** 16 of the 18 lupin dishes come from one cookbook about "chochos". The baseline and the LLM miss it; the Transformer finds it, but with false alarms on the same dish.
- **Some measured errors are label errors.** One test dish is "macaroni with shrimp salad", lists shrimp, and is not labelled as crustaceans. No model can reach 100% against such labels.

---

## 🎬 Demo App

Code: [`app/app.py`](./app/app.py)

A Streamlit page with three tabs. The look is set in [`app/style.css`](./app/style.css) and [`.streamlit/config.toml`](./.streamlit/config.toml).

**Tab 1, "What can I cook?" (ingredients → dish → allergens).**

1. Type the ingredients you have.
2. The app lists the ten best matching dishes from the 55,638 recipes in the dataset, with how many of each dish's ingredients you already have.
3. Choose a dish. The app shows what is missing, and the fine-tuned Transformer predicts the dish's allergens from its title and ingredients.

**Tab 2, "Check a dish" (dish → allergens).** Type any dish name and (optionally) its ingredients, and see the allergens the Transformer predicts. Five example buttons cover easy, hidden, tricky, name-only and allergen-free dishes.

Both tabs show the **allergens flagged**, with their EU numbers (1 to 14), and a **table of all 14 allergens** with the model's confidence as a bar and a line at the decision threshold.

**Tab 3, "Results".** The scores of all three models on the same 500 test dishes, read from `reports/results_table.csv`, and the per-allergen chart.

### How the dish search works

Code: [`src/dish_search.py`](./src/dish_search.py)

The search is a ranking rule, not a trained model. Predicting the dish name with a classifier would not work: the 55,638 recipes have almost as many different titles, so there is nearly nothing to learn per title.

- **Ranking:** dishes are sorted by the share of their ingredients you already have. 4 out of 5 (80%) comes before 4 out of 10 (40%). For equal shares, the dish that uses more of your ingredients comes first.
- **Relevance:** a dish must use at least half of the ingredients you typed.
- **Basics:** salt, pepper, water and plain cooking oil are not counted. Other oils, such as sesame or peanut oil, are counted because they can carry allergens.
- **Matching:** singular and plural are treated the same, and a short word list keeps different products apart ("chicken" does not match "chicken broth", "milk" does not match "coconut milk").

**Limits.** The search has unit tests but no quality score, because the dataset does not say which dish is the "right" answer for a set of ingredients. Some recipes in the dataset have incomplete ingredient lists. Most recipes shown here were also in the Transformer's training data, so its predictions in this tab look better than on new dishes; its real performance is the test score in the Results tab.

It can also be used from the command line:

```bash
python -m src.dish_search "egg, chicken, rice"
```

### Running the demo

The app formats what you type exactly like the training data (`name | ingredients: ...`), using the same cleaning function as preprocessing.

**What it needs:** the dataset (`python data/download_data.py`, for the first tab) and the Transformer run folder at `models/transformer_full_text` (see [the download instructions](#pre-trained-model-weights-no-retraining-required)). To keep it somewhere else, set `TRANSFORMER_DIR` in `.env`. The other two models appear in the Results tab only: the live demo uses the most accurate one.

```bash
streamlit run app/app.py
```

The first prediction can take a minute or more while the Transformer loads. After that, each dish takes a second or two. Open the app and try one dish before presenting.

---

## 📦 Requirements

### Software

- **Python 3.11 or 3.12.** The pinned `numpy==1.26.4` has no installer for Python 3.13 (see the note below).
- **Git** and **pip**.
- About 3 GB of free disk space for the packages (PyTorch is large), plus about 270 MB for the Transformer run folder.
- A **GPU is only needed to retrain the Transformer.** Everything else, including the demo, runs on a laptop CPU.

### `requirements.txt`

Every package is pinned to an exact version, so that everyone installs the same code.

| Package | Version | Used for |
|---|---|---|
| `datasets` | 3.2.0 | Downloading the dataset from Hugging Face |
| `pandas` | 2.2.3 | Tables: loading, cleaning and saving data and results |
| `numpy` | 1.26.4 | Arrays of labels and predictions |
| `scikit-learn` | 1.5.2 | TF-IDF, Logistic Regression and all metrics |
| `scikit-multilearn` | 0.2.0 | Iterative stratification for multi-label splits |
| `matplotlib` | 3.9.2 | Figures |
| `seaborn` | 0.13.2 | Heatmaps and chart styling |
| `joblib` | 1.4.2 | Saving and loading the baseline model |
| `pyarrow` | 18.1.0 | Reading and writing Parquet files |
| `langdetect` | 1.0.9 | Language detection in the EDA |
| `python-dotenv` | 1.2.4 | Reading settings and the API key from `.env` |
| `requests` | 2.34.2 | Calling the Groq API |
| `streamlit` | 1.68.0 | The demo app |
| `torch` | 2.6.0 | Training and running the Transformer |
| `transformers` | 4.49.0 | DistilBERT model and tokenizer |

Not pinned, and only needed for optional steps:

- **Jupyter** (`pip install notebook`) to re-run the notebooks. They are committed with their outputs, so they can be read on GitHub without it.
- **`gdown`** (`pip install gdown`) to download the Transformer folder from the command line.

> **Note on Python 3.13.** `pip install -r requirements.txt` fails on Python 3.13 at `numpy==1.26.4`. The shared evaluation, the zero-shot run, the error-analysis notebook and the demo in this repository were run on Python 3.13 with `numpy 2.1.3` and all other packages as pinned. For an exact match with `requirements.txt`, use Python 3.11 or 3.12.

### Environment variables (`.env`)

Secrets and local settings live in a file named `.env`, which is excluded from Git. [`.env.example`](./.env.example) shows the format.

| Variable | Required? | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Only to re-run the zero-shot LLM | Free key from [console.groq.com](https://console.groq.com) |
| `GROQ_MODEL` | No | Use a different Groq model (default `openai/gpt-oss-120b`) |
| `TRANSFORMER_DIR` | No | Transformer run folder for the demo (default `models/transformer_full_text`) |

**Never commit `.env` or an API key.**

---

## 💻 Setup and Usage

### 1. Clone the repository

```bash
git clone https://github.com/AmuuLakh/Cuisine-Allergo.git
cd Cuisine-Allergo
```

### 2. Create a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux: `python3 -m venv .venv` then `source .venv/bin/activate`.

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Create your `.env` file

```powershell
Copy-Item .env.example .env
```

Fill in `GROQ_API_KEY` only if you want to re-run the zero-shot LLM.

### 5. Download the dataset and create splits

```bash
python data/download_data.py
```

### 6. Preprocess and train the baseline

```bash
python -m src.preprocess
python -m src.baseline
```

This writes `data/processed/*.parquet` and `models/tfidf_baseline.joblib`.

### 7. Get the Transformer

Download the run folder and copy `transformer_full_text` into `models/`, as described under [Pre-trained model weights](#pre-trained-model-weights-no-retraining-required). To train it yourself instead, see [Reproducing the training in Google Colab](#reproducing-the-training-in-google-colab).

### 8. Evaluate the models

```bash
# Baseline on the full test set
python -m src.evaluate

# Transformer on the full test set
python -m src.evaluate --transformer-dir models/transformer_full_text

# Both on the same 500 dishes as the LLM
python -m src.evaluate --subset data/llm_subset_ids.json
python -m src.evaluate --transformer-dir models/transformer_full_text --subset data/llm_subset_ids.json
```

Each command prints the scores and updates `reports/results_table.csv`.

### 9. Run the zero-shot LLM (optional, needs a Groq key)

```bash
# Show the prompt without calling the API
python -m src.llm_zeroshot --dry-run

# Try 10 dishes (one request, nothing saved to reports)
python -m src.llm_zeroshot --limit 10

# Full 500-dish run (about 50 requests)
python -m src.llm_zeroshot
```

### 10. Launch the demo

```bash
streamlit run app/app.py
```

Then open the address Streamlit prints (normally http://localhost:8501).

### 11. Run the tests

```bash
python -m unittest discover -s tests -v
```

### 12. Open the notebooks

| Notebook | Content | Where to run |
|---|---|---|
| [`01_eda.ipynb`](./notebooks/01_eda.ipynb) | Data exploration | Locally (VS Code or Jupyter) |
| [`02_transformer_ablation_colab_executed.ipynb`](./notebooks/02_transformer_ablation_colab_executed.ipynb) | Transformer training and ablation | Google Colab with a T4 GPU |
| [`03_eval_and_error_analysis.ipynb`](./notebooks/03_eval_and_error_analysis.ipynb) | Model comparison and error analysis | Locally, after steps 5 to 8 |

Raw data, processed Parquet files and model weights are excluded from Git and must be generated or downloaded locally.

---

## 🔁 Reproducibility

- **Fixed seed (`42`)** for the data split, both trained models, the 500-dish sample and the LLM request.
- **Pinned dataset revision** in `data/download_data.py`, so a later change to the dataset on Hugging Face does not change our data.
- **Pinned package versions** in `requirements.txt`.
- **Split hashes.** The Transformer run records the SHA-256 hash of each split file, and the notebook checks that both ablation runs used identical files.
- **Saved predictions.** The LLM's answers and the Transformer's test probabilities are saved, so their scores can be recomputed without an API key or a GPU.
- **Saved sample.** The 500 row positions are stored in `data/llm_subset_ids.json`.
- **One scoring script** for every model.

Known limits to reproducibility: the baseline's scores differ in the third decimal between two machines (see [Model 1](#-model-1-tf-idf-baseline)); a hosted LLM may change; timings depend on hardware.

---

## 📁 Repository Structure

```text
Cuisine-Allergo/
│
├── Demo-Video.mp4               # Backup demo video
├── app/
│   ├── app.py                   # Streamlit demo
│   └── style.css                # Styles for the demo
│
├── data/
│   ├── download_data.py         # Download the dataset and create the splits
│   ├── llm_subset_ids.json      # The 500 test dishes used for the LLM comparison
│   ├── sample_menus.csv         # Tiny example file
│   ├── raw/                     # Downloaded data (Git-ignored)
│   └── processed/               # Processed splits and LLM cache (Git-ignored)
│
├── models/                      # Trained models (Git-ignored)
│   ├── tfidf_baseline.joblib
│   └── transformer_full_text/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_transformer_ablation_colab_executed.ipynb
│   └── 03_eval_and_error_analysis.ipynb
│
├── reports/
│   ├── Cuisine-Allergo_Final_Report.docx
│   ├── Cuisine-Allergo_Final_Presentation.pdf
│   ├── results_table.csv                    # All models, one row each
│   ├── *_per_class.csv                      # Per-allergen results per model
│   ├── llm_zeroshot_predictions.csv         # Saved LLM answers
│   ├── baseline_metrics.json                # Baseline: original training run
│   ├── baseline_per_class.csv
│   ├── baseline_top_words.csv
│   ├── transformer_comparison.csv           # Ablation results
│   ├── transformer_training_history.csv
│   ├── annotation_audit_sample.csv          # Manual check of 20 recipes
│   └── figures/
│
├── src/
│   ├── preprocess.py            # Text cleaning, full_text and menu_only_text
│   ├── baseline.py              # Model 1: TF-IDF + Logistic Regression
│   ├── train_transformer.py     # Model 2: DistilBERT fine-tuning and ablation
│   ├── llm_zeroshot.py          # Model 3: zero-shot LLM on 500 dishes
│   ├── evaluate.py              # Shared scoring for every model
│   └── dish_search.py           # Find dishes from ingredients (demo, tab 1)
│
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_dish_search.py
│   └── test_transformer_training.py
│
├── .streamlit/config.toml       # Theme of the demo
├── .env.example                 # Template for .env (no secrets)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚨 Limitations and Biases

### The data

- The dataset is recipe data adapted for restaurant-style use, not verified restaurant menus.
- The source has no description field: the ablation compares title-only against title-plus-ingredients, not complete restaurant menus.
- Ingredient lists may omit hidden or brand-specific ingredients.
- **Labels follow fixed conventions tied to ingredient words.** In the training set, 97.5% of dishes with "soy sauce" are labelled gluten, 96.8% of dishes with "margarine" are labelled milk, and 87.8% of dishes with "vinegar" are labelled sulphites. Models trained on this data learn those conventions; the zero-shot LLM is penalised for not following them.
- **Label noise.** The error analysis found test dishes whose labels are incomplete or wrong. The manual label review covers only 20 recipes, so the true error rate of the labels is unknown.
- **Language and cuisine.** Almost all dishes are in English and come from two recipe collections. Ingredient names from other languages and cuisines are rare.
- Lupin is heavily underrepresented, with only 2 positive test examples.

### The evaluation

- The 500-dish sample is small for rare allergens (11 mollusc dishes, 2 lupin dishes).
- The LLM result is one model, one prompt and one run. A different prompt or a few examples could change it.
- The Transformer result is a single training run with one seed.
- Speeds were measured on different machines and are comparable in order of magnitude only.

### Food safety

- Model predictions do not guarantee that a dish contains or is free from a particular allergen. Even the best model here still misses allergens.
- Cross-contamination and "may contain traces" cannot be identified from recipe text.
- The system should be presented as an aid that prompts a human check, never as a replacement for one.

---

## 🚧 Project Status

| Component | Status |
|---|---|
| Data collection and pipeline | ✅ Completed |
| Exploratory Data Analysis | ✅ Completed |
| Data preprocessing | ✅ Completed |
| TF-IDF baseline model | ✅ Completed |
| Manual label spot-check (20 recipes) | ✅ Completed |
| Transformer training and ablation | ✅ Completed |
| Zero-shot LLM on 500-dish sample | ✅ Completed |
| Shared evaluation of all three models | ✅ Completed |
| Error analysis | ✅ Completed |
| Demonstration app | ✅ Completed (dish search, live predictions with the Transformer, results of all three models) |
| Project report and presentation slides | ✅ Completed |
| Backup demo video | ✅ Completed |

---

## 📚 Sources

**Data and regulation**

- Dataset: [omerfsahan/Restaurant_Menu_Ingredient_EU_Allergen_Dataset](https://huggingface.co/datasets/omerfsahan/Restaurant_Menu_Ingredient_EU_Allergen_Dataset), Hugging Face.
- Bień, M., Gilski, M., Maciejewska, M., Taisner, W., Wiśniewski, D., Ławrynowicz, A. (2020). *RecipeNLG: A Cooking Recipes Dataset for Semi-Structured Text Generation.* INLG 2020.
- [Regulation (EU) No 1169/2011](https://eur-lex.europa.eu/eli/reg/2011/1169/oj) on the provision of food information to consumers (Annex II lists the 14 allergens).

**Methods**

- Sanh, V., Debut, L., Chaumond, J., Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
- Sechidis, K., Tsoumakas, G., Vlahavas, I. (2011). *On the Stratification of Multi-Label Data.* ECML PKDD 2011.

**Software**

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
- Szymański, P., Kajdanowicz, T. (2017). *A scikit-based Python environment for performing multi-label classification* (scikit-multilearn). arXiv:1702.01460.
- Wolf, T. et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 System Demonstrations.
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.
- [Streamlit](https://streamlit.io) for the demo app.
- [Groq API](https://console.groq.com/docs) serving the `openai/gpt-oss-120b` model for the zero-shot comparison.

---

**🥗 Cuisine-Allergo**  
*Exploring NLP for food allergen detection.*

<sub>Academic project</sub>
