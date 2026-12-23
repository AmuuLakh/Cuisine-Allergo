"""Shared evaluation for all Cuisine-Allergo models.

Every model (TF-IDF baseline, fine-tuned Transformer, zero-shot LLM) is scored
with the functions in this file, so the numbers in the final comparison table
are computed in exactly the same way.

Use it from Python:

    from src.evaluate import evaluate_model, save_results

    overall, per_class = evaluate_model(
        "distilbert_full_text", y_true, y_pred, y_prob, inference_ms_per_dish=4.2
    )
    save_results(overall, per_class)

Or score the saved baseline from the command line:

    python -m src.evaluate
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

# Same 14 labels, in the same order, as EU_ALLERGENS in data/download_data.py.
# Kept here as well so this file can be imported without the download libraries.
EU_ALLERGENS = [
    "gluten", "crustaceans", "eggs", "fish", "peanuts",
    "soybeans", "milk", "nuts", "celery", "mustard",
    "sesame", "sulphites", "lupin", "molluscs"
]

RESULTS_TABLE_PATH = "reports/results_table.csv"


def _roc_auc_per_class(y_true, y_prob):
    """ROC-AUC for each allergen. NaN when it cannot be computed.

    ROC-AUC needs both positive and negative examples, so an allergen with no
    positives in the evaluated set (possible for lupin) gets NaN.
    """
    scores = []
    for i in range(y_true.shape[1]):
        if y_prob is None or len(np.unique(y_true[:, i])) < 2:
            scores.append(np.nan)
        else:
            scores.append(roc_auc_score(y_true[:, i], y_prob[:, i]))
    return np.array(scores)


def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_prob=None,
    inference_ms_per_dish=None,
    model_size_mb=None,
    thresholds=None,
    allergens=EU_ALLERGENS,
):
    """Score one model and return (overall metrics dict, per-allergen DataFrame).

    y_true: 0/1 array of true labels, shape (dishes, allergens)
    y_pred: 0/1 array of predicted labels, same shape (after thresholding)
    y_prob: optional array of predicted probabilities, same shape. Only needed
            for ROC-AUC. The zero-shot LLM has none, so its ROC-AUC is NaN.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} differ.")
    if y_true.shape[1] != len(allergens):
        raise ValueError(f"Expected {len(allergens)} label columns, got {y_true.shape[1]}.")
    if y_prob is not None and y_prob.shape != y_true.shape:
        raise ValueError(f"y_true {y_true.shape} and y_prob {y_prob.shape} differ.")

    # Macro = average over the 14 allergens, so rare ones count as much as gluten.
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    # Micro = all predictions pooled together, so common allergens dominate.
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )

    # Per-allergen precision, recall, F1 and confusion counts.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    confusion = multilabel_confusion_matrix(y_true, y_pred)  # [[tn, fp], [fn, tp]]
    roc_auc = _roc_auc_per_class(y_true, y_prob)

    per_class = pd.DataFrame({
        "model": model_name,
        "allergen": allergens,
        "threshold": np.nan if thresholds is None else np.asarray(thresholds, dtype=float),
        "precision": precision.round(4),
        "recall": recall.round(4),
        "f1": f1.round(4),
        "roc_auc": roc_auc.round(4),
        "support": y_true.sum(axis=0),
        "tp": confusion[:, 1, 1],
        "fp": confusion[:, 0, 1],
        "fn": confusion[:, 1, 0],
        "tn": confusion[:, 0, 0],
    })

    def _rounded(value, digits=4):
        return None if value is None or np.isnan(value) else round(float(value), digits)

    overall = {
        "model": model_name,
        "n_dishes": int(len(y_true)),
        "macro_precision": _rounded(macro_p),
        "macro_recall": _rounded(macro_r),
        "macro_f1": _rounded(macro_f1),
        "micro_precision": _rounded(micro_p),
        "micro_recall": _rounded(micro_r),
        "micro_f1": _rounded(micro_f1),
        # Averaged over allergens where ROC-AUC could be computed.
        "macro_roc_auc": _rounded(np.nanmean(roc_auc)) if not np.isnan(roc_auc).all() else None,
        # Share of dishes where all 14 labels are correct at once.
        "exact_match": _rounded(accuracy_score(y_true, y_pred)),
        "inference_ms_per_dish": _rounded(inference_ms_per_dish, 3),
        "model_size_mb": _rounded(model_size_mb, 2),
    }
    return overall, per_class


def time_inference(predict_fn, inputs):
    """Run predict_fn(inputs) once and return (its output, milliseconds per dish)."""
    start = time.perf_counter()
    output = predict_fn(inputs)
    elapsed_ms = (time.perf_counter() - start) * 1000 / len(inputs)
    return output, elapsed_ms


def save_results(overall, per_class, table_path=RESULTS_TABLE_PATH, reports_dir="reports"):
    """Add this model's row to the shared results table and save its per-allergen CSV.

    If the model already has a row in the table, it is replaced, so rerunning
    an experiment never creates duplicates.
    """
    os.makedirs(os.path.dirname(table_path) or ".", exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    rows = []
    if os.path.exists(table_path):
        table = pd.read_csv(table_path)
        rows = table[table["model"] != overall["model"]].to_dict("records")
    pd.DataFrame(rows + [overall]).to_csv(table_path, index=False)

    per_class_path = os.path.join(reports_dir, f"{overall['model']}_per_class.csv")
    per_class.to_csv(per_class_path, index=False)
    return table_path, per_class_path


def evaluate_baseline(
    model_path="models/tfidf_baseline.joblib",
    data_path="data/processed/test_clean.parquet",
    text_col="full_text",
    model_name="tfidf_logreg",
    row_ids=None,
):
    """Load the saved TF-IDF baseline and score it on a data split.

    row_ids: optional list of row positions, to score only a subset
             (used for the 500-dish comparison with the LLM).
    """
    import joblib

    bundle = joblib.load(model_path)
    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]
    thresholds = np.asarray(bundle["thresholds"])
    allergens = list(bundle["allergens"])

    df = pd.read_parquet(data_path)
    if row_ids is not None:
        df = df.iloc[list(row_ids)]

    y_true = df[allergens].values

    def predict(texts):
        return classifier.predict_proba(vectorizer.transform(texts))

    y_prob, ms_per_dish = time_inference(predict, df[text_col])
    y_pred = (y_prob >= thresholds).astype(int)

    return evaluate_model(
        model_name,
        y_true,
        y_pred,
        y_prob,
        inference_ms_per_dish=ms_per_dish,
        model_size_mb=os.path.getsize(model_path) / (1024 * 1024),
        thresholds=thresholds,
        allergens=allergens,
    )


def evaluate_transformer(
    run_dir="models/transformer_full_text",
    data_path="data/processed/test_clean.parquet",
    model_name="distilbert_finetuned",
    row_ids=None,
):
    """Score the fine-tuned Transformer from the predictions saved by its training run.

    src/train_transformer.py saves the model's test-set probabilities, the true
    labels and the validation-tuned thresholds in its run folder. Scoring those
    files means no GPU (and no torch) is needed here.

    The speed and size in the returned row are the ones measured during the
    training run (on a GPU), copied from its metrics.json.
    """
    import json

    y_prob = np.load(os.path.join(run_dir, "test_probabilities.npy"))
    y_true = np.load(os.path.join(run_dir, "test_labels.npy")).astype(int)
    with open(os.path.join(run_dir, "thresholds.json"), encoding="utf-8") as file:
        saved = json.load(file)
    with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as file:
        run_metrics = json.load(file)

    allergens = list(saved["allergens"])
    thresholds = np.asarray(saved["thresholds"])
    if allergens != EU_ALLERGENS:
        raise ValueError("The Transformer's allergen order differs from EU_ALLERGENS.")

    # Safety check: the saved labels must be the test set every other model uses.
    expected = pd.read_parquet(data_path)[allergens].values
    if y_true.shape != expected.shape or not (y_true == expected).all():
        raise ValueError(f"Labels in {run_dir} do not match {data_path}.")

    if row_ids is not None:
        y_prob, y_true = y_prob[list(row_ids)], y_true[list(row_ids)]
    y_pred = (y_prob >= thresholds).astype(int)

    return evaluate_model(
        model_name,
        y_true,
        y_pred,
        y_prob,
        inference_ms_per_dish=run_metrics.get("inference_ms_per_dish"),
        model_size_mb=run_metrics.get("model_size_mb"),
        thresholds=thresholds,
        allergens=allergens,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Score the saved TF-IDF baseline, or the Transformer with --transformer-dir."
    )
    parser.add_argument("--model-path", default="models/tfidf_baseline.joblib")
    parser.add_argument("--data-path", default="data/processed/test_clean.parquet")
    parser.add_argument("--text-col", default="full_text")
    parser.add_argument("--model-name", default=None)
    parser.add_argument(
        "--transformer-dir",
        default=None,
        help="Run folder written by src/train_transformer.py, "
        "e.g. models/transformer_full_text. Scores the Transformer instead of the baseline.",
    )
    parser.add_argument(
        "--subset",
        default=None,
        help="JSON file with row positions (e.g. data/llm_subset_ids.json) "
        "to score only those dishes.",
    )
    args = parser.parse_args()

    row_ids, suffix = None, ""
    if args.subset:
        import json

        with open(args.subset, encoding="utf-8") as file:
            row_ids = json.load(file)
        # The file is either a plain list or {"row_positions": [...]}.
        if isinstance(row_ids, dict):
            row_ids = row_ids["row_positions"]
        suffix = f"_subset{len(row_ids)}"

    if args.transformer_dir:
        overall, per_class = evaluate_transformer(
            args.transformer_dir,
            args.data_path,
            (args.model_name or "distilbert_finetuned") + suffix,
            row_ids,
        )
    else:
        overall, per_class = evaluate_baseline(
            args.model_path,
            args.data_path,
            args.text_col,
            (args.model_name or "tfidf_logreg") + suffix,
            row_ids,
        )

    print(f"\n=== {overall['model']} on {overall['n_dishes']} dishes ===")
    for key, value in overall.items():
        if key not in ("model", "n_dishes"):
            print(f"{key:24s} {value}")
    print("\nPer-allergen results:\n", per_class.drop(columns="model").to_string(index=False))

    table_path, per_class_path = save_results(overall, per_class)
    print(f"\nUpdated {table_path} and saved {per_class_path}")


if __name__ == "__main__":
    main()
