import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_recall_fscore_support, f1_score
from data.download_data import EU_ALLERGENS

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


def main():
    print("Loading cleaned datasets...")
    train_df = pd.read_parquet("data/processed/train_clean.parquet")
    val_df = pd.read_parquet("data/processed/val_clean.parquet")
    test_df = pd.read_parquet("data/processed/test_clean.parquet")

    X_train, y_train = train_df["full_text"], train_df[EU_ALLERGENS].values
    X_val, y_val = val_df["full_text"], val_df[EU_ALLERGENS].values
    X_test, y_test = test_df["full_text"], test_df[EU_ALLERGENS].values

    print("Vectorizing text with TF-IDF (1-2 ngrams)...")
    vectorizer = TfidfVectorizer(
        max_features=25000,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    print("Training One-vs-Rest Logistic Regression baseline...")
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

    print("\n=== TF-IDF + Logistic Regression Test Results ===")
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
    per_class_df.to_csv("reports/baseline_per_class.csv", index=False)

    model_path = "models/tfidf_baseline.joblib"
    joblib.dump({
        "vectorizer": vectorizer,
        "classifier": clf,
        "thresholds": thresholds,
        "allergens": EU_ALLERGENS
    }, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\nSaved baseline model to {model_path} ({model_size_mb:.2f} MB)")

    metrics = {
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "micro_f1": round(float(micro_f1), 4),
        "inference_ms_per_dish": round(float(elapsed_ms), 3),
        "model_size_mb": round(float(model_size_mb), 2),
    }
    with open("reports/baseline_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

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
    trigger_df.to_csv("reports/baseline_top_words.csv", index=False)
    print("\nTop 10 trigger terms saved to reports/baseline_top_words.csv")


if __name__ == "__main__":
    main()