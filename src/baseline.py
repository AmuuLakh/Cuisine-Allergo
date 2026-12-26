import argparse
import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_recall_fscore_support, f1_score
from data.download_data import EU_ALLERGENS
from src.evaluate import evaluate_model, save_results

SEED = 42


def find_best_thresholds(y_true, y_probs):
    """Tune decision threshold per allergen on validation set to favor Recall & F1."""
    best_thresholds = []
    for i in range(y_true.shape[1]):
        best_t = 0.5
        best_score = -1
        for t in np.arange(0.25, 0.70, 0.05):
            preds = (y_probs[:, i] >= t).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(
                y_true[:, i], preds, average="binary", zero_division=0
            )
            # Slightly favor recall (F1.5-style) since missing an allergen is risky
            score = 0.4 * f1 + 0.6 * r if r > 0 else 0
            if score > best_score:
                best_score = score
                best_t = t
        best_thresholds.append(round(float(best_t), 2))
    return np.array(best_thresholds)


def main(text_col="full_text"):
    print("Loading cleaned datasets...")
    train_df = pd.read_parquet("data/processed/train_clean.parquet")
    val_df = pd.read_parquet("data/processed/val_clean.parquet")
    test_df = pd.read_parquet("data/processed/test_clean.parquet")

    X_train, y_train = train_df[text_col], train_df[EU_ALLERGENS].values
    X_val, y_val = val_df[text_col], val_df[EU_ALLERGENS].values
    X_test, y_test = test_df[text_col], test_df[EU_ALLERGENS].values

    run_name = "baseline" if text_col == "full_text" else "ingredients_only_baseline"
    model_filename = (
        "tfidf_baseline.joblib" if text_col == "full_text"
        else "tfidf_ingredients_only.joblib"
    )

    print(f"Vectorizing {text_col} with TF-IDF (1-2 ngrams)...")
    vectorizer = TfidfVectorizer(
        max_features=25000,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    print(f"Training One-vs-Rest Logistic Regression {run_name}...")
    clf = OneVsRestClassifier(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
            C=1.0
        ),
        n_jobs=-1
    )
    clf.fit(X_train_tfidf, y_train)

    # Tune thresholds on validation set
    val_probs = clf.predict_proba(X_val_tfidf)
    thresholds = find_best_thresholds(y_val, val_probs)

    # Measure inference speed on test set
    start_time = time.perf_counter()
    X_test_tfidf = vectorizer.transform(X_test)
    test_probs = clf.predict_proba(X_test_tfidf)
    test_preds = (test_probs >= thresholds).astype(int)
    elapsed_ms = ((time.perf_counter() - start_time) / len(X_test)) * 1000

    # Overall metrics
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, test_preds, average="macro", zero_division=0
    )
    micro_f1 = f1_score(y_test, test_preds, average="micro", zero_division=0)

    print(f"\n=== TF-IDF + Logistic Regression ({text_col}) Test Results ===")
    print(f"Macro-F1:        {macro_f1:.4f}")
    print(f"Micro-F1:        {micro_f1:.4f}")
    print(f"Macro-Precision: {macro_p:.4f}")
    print(f"Macro-Recall:    {macro_r:.4f}")
    print(f"Inference time:  {elapsed_ms:.3f} ms / dish")

    # Per-class breakdown
    per_class_rows = []
    for i, allergen in enumerate(EU_ALLERGENS):
        p, r, f1, _ = precision_recall_fscore_support(
            y_test[:, i], test_preds[:, i], average="binary", zero_division=0
        )
        per_class_rows.append({
            "allergen": allergen,
            "threshold": thresholds[i],
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": int(y_test[:, i].sum())
        })
    per_class_df = pd.DataFrame(per_class_rows)
    print("\nPer-Class Results:\n", per_class_df.to_string(index=False))

    # Save results and model artifact
    os.makedirs("reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    if text_col == "full_text":
        per_class_df.to_csv("reports/baseline_per_class.csv", index=False)

    model_path = os.path.join("models", model_filename)
    joblib.dump({
        "vectorizer": vectorizer,
        "classifier": clf,
        "thresholds": thresholds,
        "allergens": EU_ALLERGENS,
        "text_column": text_col,
        "label_source": "allergens_primary",
    }, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\nSaved baseline model to {model_path} ({model_size_mb:.2f} MB)")

    metrics = {
        "text_column": text_col,
        "label_source": "allergens_primary",
        "scikit_learn_version": sklearn_version,
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "micro_f1": round(float(micro_f1), 4),
        "inference_ms_per_dish": round(float(elapsed_ms), 3),
        "model_size_mb": round(float(model_size_mb), 2),
    }
    with open(f"reports/{run_name}_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    if text_col == "ingredients_only_text":
        overall, shared_per_class = evaluate_model(
            "tfidf_ingredients_only",
            y_test,
            test_preds,
            test_probs,
            inference_ms_per_dish=elapsed_ms,
            model_size_mb=model_size_mb,
            thresholds=thresholds,
        )
        save_results(overall, shared_per_class)

    # Save the strongest 10 positive terms for each allergen.
    feature_names = np.array(vectorizer.get_feature_names_out())
    trigger_rows = []
    for i, allergen in enumerate(EU_ALLERGENS):
        if i < len(clf.estimators_):
            coefs = clf.estimators_[i].coef_[0]
            top_idx = np.argsort(coefs)[-10:][::-1]
            for rank, feature_idx in enumerate(top_idx, start=1):
                trigger_rows.append({
                    "allergen": allergen,
                    "rank": rank,
                    "term": feature_names[feature_idx],
                    "coefficient": round(float(coefs[feature_idx]), 4),
                })

    trigger_df = pd.DataFrame(trigger_rows)
    trigger_path = f"reports/{run_name}_top_words.csv"
    trigger_df.to_csv(trigger_path, index=False)
    print(f"\nTop 10 trigger terms saved to {trigger_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the TF-IDF allergen baseline.")
    parser.add_argument(
        "--text-col",
        choices=("full_text", "ingredients_only_text"),
        default="full_text",
        help="Text field to train on (default: full_text).",
    )
    main(parser.parse_args().text_col)