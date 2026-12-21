# 🥗 Cuisine-Allergo

### EU Allergen Detection Using Natural Language Processing

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white) ![NLP](https://img.shields.io/badge/NLP-Multi--Label%20Classification-purple) ![Models](https://img.shields.io/badge/Models-TF--IDF%20%7C%20Transformers-orange) ![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

Cuisine-Allergo is an NLP project that predicts **14 EU-regulated allergen labels** from recipe titles and ingredient lists. It explores different approaches to multi-label text classification, starting with a TF-IDF and Logistic Regression baseline.

> ⚠️ **A note about the data:** The dataset is RecipeNLG-derived recipe data adapted for restaurant-style use, not verified restaurant menus. It has no separate description field, so the ablation compares **title only** with **title plus ingredients**. This limits how well results may apply to actual restaurant menus.

---

## 👥 Team

| Member | Role |
|---|---|
| Amisha (Member 1) | Data pipeline, EDA, preprocessing, TF-IDF baseline |
| Abdullah (Member 2) | Fine-tuned Transformer and ablation study |
| Shreya (Member 3) | Shared evaluation, error analysis, zero-shot LLM benchmark, demo |

---

## 📌 Contents

- [Project Progress](#-project-progress)
- [Project Goal](#-project-goal)
- [Dataset](#-dataset)
- [Data Exploration](#-data-exploration)
- [Preprocessing](#-preprocessing)
- [Baseline Model](#-baseline-model)
- [Transformer and Ablation](#-transformer-and-ablation)
- [Setup and Usage](#-setup-and-usage)
- [Repository Structure](#-repository-structure)
- [Limitations and Next Steps](#-limitations-and-next-steps)

---

## 🚧 Project Progress

| Component | Status |
|---|---|
| Data collection and pipeline | ✅ Completed |
| Exploratory Data Analysis | ✅ Completed |
| Data preprocessing | ✅ Completed |
| TF-IDF baseline model | ✅ Completed |
| Manual label spot-check (20 recipes) | ✅ Completed |
| Transformer training and ablation | ✅ Full-text and title-only GPU runs completed; artifacts backed up to Google Drive |
| Zero-shot LLM on 500-dish sample | ✅ Implemented and evaluated |
| Shared model evaluation | 🛠️ Implemented for baseline/LLM; Transformer integration pending |
| Error analysis | ✅ Baseline vs. LLM notebook completed; Transformer comparison pending |
| Demonstration app | 🛠️ Streamlit app implemented; Transformer model connection pending |

**Current stage:** The data pipeline, EDA, baseline, Transformer ablation, and baseline-vs-LLM analysis are complete. The Transformer still needs integration into the shared evaluation and demo before the final comparison is complete.

---

## 🎯 Project Goal

The aim is to compare NLP methods for identifying potential allergens in food-related text.

The project focuses on the 14 allergen categories listed in [EU Regulation 1169/2011](https://eur-lex.europa.eu/eli/reg/2011/1169/oj):

| # | Allergen | # | Allergen |
|---:|---|---:|---|
| 1 | Gluten | 8 | Nuts |
| 2 | Crustaceans | 9 | Celery |
| 3 | Eggs | 10 | Mustard |
| 4 | Fish | 11 | Sesame |
| 5 | Peanuts | 12 | Sulphites |
| 6 | Soybeans | 13 | Lupin |
| 7 | Milk | 14 | Molluscs |

Since a recipe can contain multiple allergens, this is treated as a **multi-label classification** task.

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

The data is split using iterative multi-label stratification with a fixed random seed (`42`).

| Split | Percentage | Records |
|---|---:|---:|
| Training | 80% | 44,510 |
| Validation | 10% | 5,564 |
| Testing | 10% | 5,564 |
| **Total** | **100%** | **55,638** |

Raw data and processed splits are stored locally and excluded from Git. They can be recreated using the download script.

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
- **Language:** In a seeded sample of 1,000 training records, 992 were identified as English, 6 as Italian and 2 as other languages.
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

## ⚙️ Preprocessing

Text cleaning and preparation are handled in `src/preprocess.py`.

Two text inputs are created:

| Input | Content |
|---|---|
| `full_text` | Recipe title and ingredients |
| `menu_only_text` | Recipe title only |

The code also supports a description field if one becomes available. The current dataset does not contain a separate description field.

The baseline model uses `full_text`.

---

## 🤖 Baseline Model

The first model uses **TF-IDF with One-vs-Rest Logistic Regression**.

### Model configuration

- Unigrams and bigrams
- Maximum of 25,000 features
- Balanced class weights
- Random seed: `42`
- Individual decision thresholds tuned on the validation set to balance recall and F1
- Top 10 positive terms extracted for each allergen

### 📈 Test Results

| Metric | Result |
|---|---:|
| Macro Precision | 0.9166 |
| Macro Recall | 0.9354 |
| Macro F1 | 0.9188 |
| Micro F1 | 0.9416 |
| Time per recipe | 0.074 ms |
| Model size | 3.58 MB |

Detailed reports:

- [Overall metrics](./reports/baseline_metrics.json)
- [Per-allergen results](./reports/baseline_per_class.csv)
- [Top 10 terms per allergen](./reports/baseline_top_words.csv)

> **Note:** Lupin has only 2 positive examples in the test set. Its F1-score of 0.6667 is therefore not a reliable measure of performance.

Prediction time includes text vectorization and model prediction on the machine used for the experiment. Results may vary across hardware.

---

## 🧠 Transformer and Ablation

`src/train_transformer.py` trains a 14-label `distilbert-base-uncased` model with `BCEWithLogitsLoss` and per-class positive weights computed from the training split. It selects a checkpoint using validation loss and calibrates per-class thresholds on validation data using recall-oriented F2. It evaluates once on the held-out test split.

The executed notebook [`notebooks/02_transformer_ablation_colab_executed.ipynb`](./notebooks/02_transformer_ablation_colab_executed.ipynb) contains the Colab workflow, saved training outputs, and the final comparison. It is the notebook to open when reviewing or rerunning the Transformer work.

### Pre-trained model weights (no retraining required)

Because the fine-tuned DistilBERT weights are too large for Git (~256 MB per run), both trained models and their full run artifacts (weights, tokenizer, calibrated thresholds, per-class metrics, test predictions, and training histories) are shared in Google Drive:

**[Download `transformer_runs` from Google Drive](https://drive.google.com/drive/folders/1exXcmF574hzX9qfgR707LAvNSViyx-yo?usp=sharing)**

You **do not** need to rerun Colab training to evaluate the Transformer, inspect its per-class results, or connect it to the Streamlit demo. Download the folder directly from the link above, or pull it in Python with `gdown`:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1exXcmF574hzX9qfgR707LAvNSViyx-yo?usp=sharing" -O ./models/transformer_runs
```

Once downloaded, load either run from its `model/` subfolder (`./models/transformer_runs/transformer_full_text/model` or `./models/transformer_runs/transformer_menu_only_text/model`) using `AutoTokenizer.from_pretrained(<path>)` and `AutoModelForSequenceClassification.from_pretrained(<path>)`.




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

The current dataset has no description field. Therefore, the ablation compares **dish title only** (`menu_only_text`) with **dish title plus ingredients** (`full_text`); it is not description-only versus full restaurant-menu text. Describe the data as recipe data used as a restaurant-style proxy, not verified restaurant menus.

Each run saves validation thresholds, training history, per-class and aggregate metrics, test predictions, and split SHA-256 hashes under `models/transformer_<text-column>/`. The full-text training curve is saved to `reports/figures/training_curves.png`; the title-only curve is saved to `reports/figures/training_curves_menu_only.png`. Do not commit model weights.

### Colab results (T4 GPU)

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

The [aggregate results](./reports/transformer_comparison.csv) and [epoch losses](./reports/transformer_training_history.csv) are available locally, along with the full-text and title-only training curves in `reports/figures/`. Detailed per-class metrics, thresholds, predictions, and model files are in the Google Drive backup.

These are results on a recipe dataset whose labels are tied to the listed ingredients. The full-text score reflects explicit ingredient evidence and must not be presented as proof that the model can infer undisclosed allergens from dish names or guarantee food safety. Lupin has only two positive test recipes, so its per-class score is especially uncertain.

### Connecting the Transformer to the demo

The Streamlit app currently loads Model 2 from a Hugging Face Hub repository configured with `HF_MODEL_ID`. The trained model has not been uploaded there; it is backed up in Google Drive. Before the Transformer panel can run, the team must either upload/share the model and configure the app, or change the app to load the model from another accessible location.

The app's current threshold reader also expects either a list of thresholds or a dictionary keyed by allergen name. The trainer saves an object containing `allergens` and a nested `thresholds` list. The app must be updated to read that format (or the exported file must be transformed) so demo predictions use the calibrated thresholds rather than its default threshold.

---

## 💻 Setup and Usage

### Requirements

- Python 3
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Cuisine-Allergo.git
cd Cuisine-Allergo
```

### 2. Create a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the dataset and create splits

```bash
python data/download_data.py
```

### 5. Run preprocessing and train the baseline

```bash
python -m src.preprocess
python -m src.baseline
```

For the Transformer comparison, run [`notebooks/02_transformer_ablation_colab_executed.ipynb`](./notebooks/02_transformer_ablation_colab_executed.ipynb) in Colab with a GPU, or use the two CLI commands in the Transformer section.

### 6. Run tests

```bash
python -m unittest discover -s tests -v
```

### 7. Explore the notebook

Open `notebooks/01_eda.ipynb` in VS Code/Jupyter. Run `notebooks/02_transformer_ablation_colab_executed.ipynb` in Colab with a GPU.

The baseline model is saved to:

```text
models/tfidf_baseline.joblib
```

Raw data, processed Parquet files and model weights are excluded from Git and must be generated locally.

---

## 📁 Repository Structure

```text
Cuisine-Allergo/
│
├── data/
│   ├── download_data.py
│   ├── sample_menus.csv
│   ├── raw/                     # Downloaded data (Git-ignored)
│   └── processed/               # Processed data (Git-ignored)
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_transformer_ablation_colab_executed.ipynb
│   └── 03_eval_and_error_analysis.ipynb
│
├── reports/
│   ├── baseline_metrics.json
│   ├── baseline_per_class.csv
│   ├── baseline_top_words.csv
│   ├── results_table.csv
│   ├── transformer_comparison.csv
│   ├── transformer_training_history.csv
│   ├── annotation_audit_sample.csv
│   └── figures/
│
├── src/
│   ├── preprocess.py
│   ├── baseline.py
│   ├── train_transformer.py
│   ├── evaluate.py
│   └── llm_zeroshot.py
│
├── tests/
│   ├── test_data_pipeline.py
│   └── test_transformer_training.py
│
├── app/
│   └── app.py
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations and Next Steps

### Current limitations

- The dataset is recipe data adapted for restaurant-style use, not verified restaurant menus.
- The source has no description field: the ablation compares title-only against title-plus-ingredients, not complete restaurant menus.
- Ingredient lists may omit hidden or brand-specific ingredients.
- Cross-contamination cannot be identified from recipe text.
- Lupin is heavily underrepresented, with only 2 positive test examples.
- The manual label review covers only 20 recipes.
- Model predictions do not guarantee that a dish contains or is free from a particular allergen.

### What's next?

- [x] Fine-tune the Transformer on title-plus-ingredients text.
- [x] Run the title-only vs. title-plus-ingredients ablation on the same splits.
- [x] Run the zero-shot LLM comparison on the 500-dish sample.
- [x] Add shared evaluation helpers and a baseline-vs-LLM comparison notebook.
- [ ] Integrate the Transformer results into the shared table and error analysis.
- [ ] Connect and test the Transformer in the Streamlit app.
- [ ] Complete the final evaluation and presentation materials.

---

**🥗 Cuisine-Allergo**  
*Exploring NLP for food allergen detection.*

<sub>Academic project · Work in progress</sub>
