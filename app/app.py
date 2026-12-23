"""Cuisine-Allergo live demo.

Tab 1, "Try a dish": type a dish and see which of the 14 EU allergens our best
model, the fine-tuned Transformer, predicts.
Tab 2, "Results": the test scores of all three models, including the zero-shot
LLM, read from reports/results_table.csv.

Run from the project folder:

    streamlit run app/app.py

The Transformer needs the run folder written by src/train_transformer.py
(download link in the README) at models/transformer_full_text, or at the path
given by TRANSFORMER_DIR in .env.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Let the app import from src/ when started with "streamlit run app/app.py".
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.evaluate import EU_ALLERGENS  # noqa: E402
from src.preprocess import clean_text  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
except ImportError:
    pass

STYLE_PATH = os.path.join(PROJECT_ROOT, "app", "style.css")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "reports", "results_table.csv")
TRANSFORMER_DIR = os.environ.get("TRANSFORMER_DIR", "").strip() or os.path.join(
    PROJECT_ROOT, "models", "transformer_full_text"
)

# Preset dishes for the demo: (button label, dish name, ingredients).
PRESETS = [
    ("Easy: pancakes", "Classic pancakes",
     "flour, milk, eggs, butter, sugar, baking powder, salt"),
    ("Hidden allergens: Caesar salad", "Caesar salad",
     "romaine lettuce, croutons, parmesan, worcestershire sauce, anchovy paste, "
     "mayonnaise, lemon juice, garlic"),
    ("Tricky wording: vegan egg salad", "Vegan egg salad",
     "vegan mayonnaise, dijon mustard, extra-firm tofu, celery, turmeric, black salt"),
    ("Dish name only: pad thai", "Pad thai with shrimp", ""),
    ("No allergens: fruit salad", "Fruit salad",
     "strawberries, banana, mango, orange juice, fresh mint"),
]

# The rows of results_table.csv scored on the same 500 dishes, so they can be compared.
SAME_500_DISHES = {
    "distilbert_finetuned_subset500": "Fine-tuned Transformer",
    "tfidf_logreg_subset500": "TF-IDF baseline",
    "llm_zeroshot_openai-gpt-oss-120b": "Zero-shot LLM",
}


def build_model_text(dish_name, ingredients):
    """Format the input the same way src/preprocess.py formats the training data."""
    name = clean_text(dish_name)
    ingredient_text = clean_text(ingredients)
    if ingredient_text:
        return f"{name} | ingredients: {ingredient_text}"
    return name


@st.cache_resource
def load_transformer(run_dir):
    """Load the fine-tuned Transformer from its run folder (once per session).

    The folder holds model/ (weights and tokenizer) and thresholds.json, which
    looks like {"allergens": [...14 names...], "thresholds": [...14 numbers...]}.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = os.path.join(run_dir, "model")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    with open(os.path.join(run_dir, "thresholds.json"), encoding="utf-8") as file:
        saved = json.load(file)
    return tokenizer, model, dict(zip(saved["allergens"], saved["thresholds"]))


def predict_transformer(run_dir, text):
    """Return one probability and one threshold per allergen, in EU_ALLERGENS order."""
    import torch

    tokenizer, model, saved_thresholds = load_transformer(run_dir)
    # Same settings as training: lower-cased text, cut off at 256 tokens.
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        outputs = torch.sigmoid(model(**inputs).logits)[0].numpy()

    # The model names its 14 outputs in config.json; look each allergen up by name.
    by_name = {str(model.config.id2label[i]).lower(): outputs[i] for i in range(len(outputs))}
    probabilities = np.array([by_name[name] for name in EU_ALLERGENS])
    thresholds = np.array([saved_thresholds[name] for name in EU_ALLERGENS])
    return probabilities, thresholds


def verdict_html(flagged):
    """The answer: a chip per flagged allergen, with its EU number (1-14)."""
    chips = "".join(
        f'<span class="chip"><b>{i + 1}</b>{name.capitalize()}</span>'
        for i, name in enumerate(EU_ALLERGENS) if flagged[i]
    )
    if not chips:
        return '<div class="verdict"><div class="title none">No allergen flagged</div></div>'
    return (f'<div class="verdict"><div class="title">Allergens flagged</div>'
            f'<div class="chips">{chips}</div></div>')


def bar_html(probability, threshold):
    """A confidence bar (0-100%) with a vertical mark at the decision threshold."""
    flagged = "flagged" if probability >= threshold else ""
    return (f'<div class="cell"><div class="track">'
            f'<div class="fill {flagged}" style="width:{probability:.1%}"></div>'
            f'<div class="mark" style="left:{threshold:.1%}"></div></div>'
            f'<div class="value {flagged}">{probability:.0%}</div></div>')


def confidence_html(probabilities, thresholds):
    """A row per allergen with its confidence bar, most confident first."""
    rows = "".join(
        f'<tr><td class="name"><span>{i + 1}</span>{EU_ALLERGENS[i].capitalize()}</td>'
        f"<td>{bar_html(probabilities[i], thresholds[i])}</td></tr>"
        for i in np.argsort(probabilities)[::-1]
    )
    return (f'<table class="confidence"><thead><tr><th class="name">Allergen</th>'
            f"<th>Confidence</th></tr></thead><tbody>{rows}</tbody></table>"
            '<div class="legend">Bar: the model\'s confidence. Vertical line: the threshold it must '
            "reach to flag the allergen. Red: flagged.</div>")


def choose_preset(name, ingredients):
    """Fill the two input boxes when an example button is clicked."""
    st.session_state["dish_name"] = name
    st.session_state["ingredients"] = ingredients


def show_dish_tab():
    """Tab 1: inputs on the left, the Transformer's prediction on the right."""
    st.session_state.setdefault("dish_name", PRESETS[0][1])
    st.session_state.setdefault("ingredients", PRESETS[0][2])

    left, right = st.columns([1, 2], gap="large")
    with left:
        dish_name = st.text_input("Dish name", key="dish_name")
        ingredients = st.text_area("Ingredients (optional)", key="ingredients", height=130)
        # Leaving a text box already reruns the page; the button makes that obvious.
        st.button("Check allergens", type="primary", width="stretch")
        st.markdown("**Or try an example**")
        for label, name, preset_ingredients in PRESETS:
            st.button(label, on_click=choose_preset, args=(name, preset_ingredients),
                      width="stretch")

    text = build_model_text(dish_name, ingredients)
    with right:
        if not text:
            st.info("Enter a dish name to get predictions.")
            return
        if not os.path.isdir(os.path.join(TRANSFORMER_DIR, "model")):
            st.error("Transformer files not found. Download `transformer_full_text` (link in "
                     "the README) into `models/`, or set `TRANSFORMER_DIR` in `.env`.")
            return
        try:
            with st.spinner("Checking the dish..."):
                probabilities, thresholds = predict_transformer(TRANSFORMER_DIR, text)
        except Exception as error:
            st.error(f"Could not run the Transformer: {error}")
            return

        st.html(verdict_html(probabilities >= thresholds))
        st.html(confidence_html(probabilities, thresholds))
        with st.expander("Exact text sent to the model"):
            st.code(text, language=None, wrap_lines=True)


def show_results_tab():
    """Tab 2: scores of the three models on the same 500 test dishes."""
    if not os.path.exists(RESULTS_PATH):
        st.info("No results yet. Run `python -m src.evaluate` first.")
        return
    results = pd.read_csv(RESULTS_PATH).set_index("model")
    results = results.loc[[name for name in SAME_500_DISHES if name in results.index]]

    st.subheader("Three models, the same 500 test dishes")
    st.dataframe(
        pd.DataFrame({
            "Model": [SAME_500_DISHES[name] for name in results.index],
            "Macro F1": results["macro_f1"].to_numpy(),
            "Macro recall": results["macro_recall"].to_numpy(),
            "Macro precision": results["macro_precision"].to_numpy(),
            "All 14 correct": results["exact_match"].to_numpy() * 100,
            "Time per dish": results["inference_ms_per_dish"].to_numpy(),
        }),
        hide_index=True,
        column_config={
            "Macro F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            "Macro recall": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            "Macro precision": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            "All 14 correct": st.column_config.NumberColumn(format="%.1f%%"),
            "Time per dish": st.column_config.NumberColumn(format="%.1f ms"),
        },
    )
    st.markdown(
        "- **Recall** is the share of real allergens the model finds. It matters most here, "
        "because a missed allergen can hurt someone.\n"
        "- **Macro** means each of the 14 allergens counts equally, including the rare ones.\n"
        "- **Times** come from different machines (Colab GPU for the Transformer, laptop for the "
        "baseline, web API for the LLM), so compare them only roughly.\n"
        "- **The live demo uses the fine-tuned Transformer**, the best of the three."
    )
    chart = os.path.join(PROJECT_ROOT, "reports", "figures", "per_allergen_comparison.png")
    if os.path.exists(chart):
        st.subheader("Scores for each allergen")
        st.image(chart)


def main():
    st.set_page_config(page_title="Cuisine-Allergo", page_icon="🥗", layout="wide")
    st.html(Path(STYLE_PATH))
    st.title("Cuisine-Allergo")
    st.markdown("Which of the 14 EU allergens are in this dish? "
                "**Research demo: never use it to decide whether a dish is safe to eat.**")

    dish_tab, results_tab = st.tabs(["Try a dish", "Results"])
    with dish_tab:
        show_dish_tab()
    with results_tab:
        show_results_tab()


main()
