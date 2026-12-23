"""Cuisine-Allergo live demo.

Type a dish and see which of the 14 EU allergens each model predicts, side by
side: the TF-IDF baseline and the fine-tuned Transformer.

Run from the project folder:

    streamlit run app/app.py

The Transformer column needs the run folder written by src/train_transformer.py
(download link in the README) at models/transformer_full_text, or at the path
given by TRANSFORMER_DIR in .env.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Let the app import from src/ when started with "streamlit run app/app.py".
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import clean_text  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
except ImportError:
    pass

BASELINE_PATH = os.path.join(PROJECT_ROOT, "models", "tfidf_baseline.joblib")
TRANSFORMER_DIR = os.environ.get("TRANSFORMER_DIR", "").strip() or os.path.join(
    PROJECT_ROOT, "models", "transformer_full_text"
)

# Preset dishes for the demo: (button label, dish name, ingredients).
PRESETS = [
    ("Obvious ingredients", "Classic pancakes",
     "flour, milk, eggs, butter, sugar, baking powder, salt"),
    ("Hidden allergens", "Caesar salad",
     "romaine lettuce, croutons, parmesan, worcestershire sauce, anchovy paste, "
     "mayonnaise, lemon juice, garlic"),
    ("Dish name only", "Pad thai with shrimp", ""),
    ("No allergens", "Fruit salad",
     "strawberries, banana, mango, orange juice, fresh mint"),
]


def build_model_text(dish_name, ingredients):
    """Format the input the same way src/preprocess.py formats the training data."""
    name = clean_text(dish_name)
    ingredient_text = clean_text(ingredients)
    if ingredient_text:
        return f"{name} | ingredients: {ingredient_text}"
    return name


@st.cache_resource
def load_baseline():
    """Load the saved TF-IDF + logistic regression model (once per session)."""
    return joblib.load(BASELINE_PATH)


def predict_baseline(bundle, text):
    """Return one probability per allergen and the words behind each prediction."""
    features = bundle["vectorizer"].transform([text])
    probabilities = bundle["classifier"].predict_proba(features)[0]

    # For a linear model, (word weight in this dish) x (learned coefficient)
    # is exactly how much that word pushed the prediction up.
    feature_names = bundle["vectorizer"].get_feature_names_out()
    row = features.toarray()[0]
    trigger_words = []
    for estimator in bundle["classifier"].estimators_:
        contributions = row * estimator.coef_[0]
        top = np.argsort(contributions)[::-1][:3]
        trigger_words.append([feature_names[i] for i in top if contributions[i] > 0])
    return probabilities, trigger_words


@st.cache_resource
def load_transformer(run_dir):
    """Load the fine-tuned Transformer from its run folder (once per session).

    The folder holds model/ (weights and tokenizer) and thresholds.json, which
    looks like {"allergens": [...14 names...], "thresholds": [...14 numbers...]}.
    """
    import json

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = os.path.join(run_dir, "model")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    with open(os.path.join(run_dir, "thresholds.json"), encoding="utf-8") as file:
        saved = json.load(file)
    return tokenizer, model, dict(zip(saved["allergens"], saved["thresholds"]))


def predict_transformer(run_dir, text, allergens):
    """Return (probabilities, thresholds) in the same allergen order as the baseline."""
    import torch

    tokenizer, model, saved_thresholds = load_transformer(run_dir)
    # Same settings as training: lower-cased text, cut off at 256 tokens.
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        outputs = torch.sigmoid(model(**inputs).logits)[0].numpy()

    # The model names its 14 outputs in config.json; look each allergen up by name.
    by_name = {str(model.config.id2label[i]).lower(): outputs[i] for i in range(len(outputs))}
    probabilities = np.array([by_name[name] for name in allergens])
    thresholds = np.array([saved_thresholds[name] for name in allergens])
    return probabilities, thresholds


def show_predictions(allergens, probabilities, thresholds, trigger_words=None):
    """Draw the detected allergens, then one confidence bar per allergen."""
    detected = [name for name, p, t in zip(allergens, probabilities, thresholds) if p >= t]
    if detected:
        st.error("**Contains:** " + ", ".join(name.capitalize() for name in detected))
    else:
        st.success("**No allergens detected**")

    # Highest confidence first.
    for i in np.argsort(probabilities)[::-1]:
        flagged = probabilities[i] >= thresholds[i]
        label = f"{'🔴' if flagged else '⚪'} {allergens[i].capitalize()}: {probabilities[i]:.0%}"
        if flagged and trigger_words and trigger_words[i]:
            label += f"  (because of: {', '.join(trigger_words[i])})"
        st.progress(float(probabilities[i]), text=label)

    with st.expander("Decision thresholds"):
        st.caption("An allergen is flagged when its confidence reaches its threshold. "
                   "Thresholds were tuned on the validation set to favour recall.")
        st.dataframe(
            pd.DataFrame({"allergen": allergens, "threshold": np.round(thresholds, 2)}),
            hide_index=True,
        )


def main():
    st.set_page_config(page_title="Cuisine-Allergo", page_icon="🥗", layout="wide")
    st.title("🥗 Cuisine-Allergo")
    st.write("Predict the 14 EU-regulated allergens from a dish name and its ingredients.")
    st.warning(
        "Research demo only. Predictions can be wrong and must not be used to decide "
        "whether a dish is safe for someone with an allergy."
    )

    if not os.path.exists(BASELINE_PATH):
        st.error("Baseline model not found. Run `python -m src.baseline` first.")
        st.stop()
    bundle = load_baseline()
    allergens = list(bundle["allergens"])

    # Preset buttons fill in the two input boxes.
    st.session_state.setdefault("dish_name", PRESETS[0][1])
    st.session_state.setdefault("ingredients", PRESETS[0][2])
    st.write("**Try an example:**")
    for column, (label, name, ingredients) in zip(st.columns(len(PRESETS)), PRESETS):
        if column.button(label, use_container_width=True):
            st.session_state["dish_name"] = name
            st.session_state["ingredients"] = ingredients

    dish_name = st.text_input("Dish name", key="dish_name")
    ingredients = st.text_area(
        "Ingredients (optional: leave empty to predict from the name alone)",
        key="ingredients",
    )

    text = build_model_text(dish_name, ingredients)
    if not text:
        st.info("Enter a dish name to get predictions.")
        st.stop()
    st.caption(f"Text sent to the models: `{text}`")

    left, right = st.columns(2)

    with left:
        st.subheader("Model 1: TF-IDF + Logistic Regression")
        probabilities, trigger_words = predict_baseline(bundle, text)
        show_predictions(allergens, probabilities, np.asarray(bundle["thresholds"]),
                         trigger_words)

    with right:
        st.subheader("Model 2: Fine-tuned Transformer")
        if not os.path.isdir(os.path.join(TRANSFORMER_DIR, "model")):
            st.info("Model files not found. Download `transformer_full_text` (link in "
                    "the README) into `models/`, or set `TRANSFORMER_DIR` in `.env`.")
        else:
            try:
                probabilities, thresholds = predict_transformer(TRANSFORMER_DIR, text, allergens)
                show_predictions(allergens, probabilities, thresholds)
            except Exception as error:
                st.error(f"Could not run the Transformer: {error}")

main()
