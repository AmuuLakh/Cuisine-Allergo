# 🥗 Cuisine-Allergo

### EU Allergen Detection Using Natural Language Processing

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white) ![NLP](https://img.shields.io/badge/NLP-Multi--Label%20Classification-purple) ![Models](https://img.shields.io/badge/Models-TF--IDF%20%7C%20Transformers-orange) ![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

Cuisine-Allergo is an NLP project that predicts **14 EU-regulated allergen labels** from recipe titles and ingredient lists. It explores different approaches to multi-label text classification, starting with a TF-IDF and Logistic Regression baseline.

> ⚠️ **A note about the data:** The dataset contains home recipes, not verified restaurant menus. It also has no separate description field, which limits how well the results may apply to actual restaurant menus.

---

## 📌 Contents

- [Project Progress](#-project-progress)
- [Project Goal](#-project-goal)
- [Dataset](#-dataset)
- [Data Exploration](#-data-exploration)
- [Preprocessing](#-preprocessing)
- [Baseline Model](#-baseline-model)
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
| Fine-tuned Transformer | ⏳ Planned |
| Ablation study | ⏳ Planned |
| Zero-shot classification | ⏳ Planned |
| Shared model evaluation | ⏳ Planned |
| Error analysis | ⏳ Planned |
| Demonstration app | ⏳ Planned |

**Current stage:** The data pipeline, EDA and first baseline are complete. Further model development and comparisons are still in progress.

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
| Total records | 55,638 |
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

- **Label imbalance:** Gluten is the most common allergen, with 27,909 training examples. Lupin is the rarest, with only 14.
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

### 6. Run tests

```bash
python -m unittest discover -s tests -v
```

### 7. Explore the notebook

Open `notebooks/01_eda.ipynb` in VS Code or Jupyter.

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
│   └── 01_eda.ipynb
│
├── reports/
│   ├── baseline_metrics.json
│   ├── baseline_per_class.csv
│   ├── baseline_top_words.csv
│   ├── annotation_audit_sample.csv
│   └── figures/
│
├── src/
│   ├── preprocess.py
│   └── baseline.py
│
├── tests/
│   └── test_data_pipeline.py
│
├── app/                         # Demo planned
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations and Next Steps

### Current limitations

- The dataset contains home recipes rather than confirmed restaurant menus.
- Ingredient lists may omit hidden or brand-specific ingredients.
- Cross-contamination cannot be identified from recipe text.
- Lupin is heavily underrepresented, with only 2 positive test examples.
- The manual label review covers only 20 recipes.
- Model predictions do not guarantee that a dish contains or is free from a particular allergen.

### What's next?

- [ ] Fine-tune a Transformer model.
- [ ] Run an ablation study.
- [ ] Implement zero-shot classification.
- [ ] Compare all models using the same evaluation metrics.
- [ ] Perform error analysis.
- [ ] Build a demonstration app.
- [ ] Complete the final evaluation.

---

**🥗 Cuisine-Allergo**  
*Exploring NLP for food allergen detection.*

<sub>Academic project · Work in progress</sub>