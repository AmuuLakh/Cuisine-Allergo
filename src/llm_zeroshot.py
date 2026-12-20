"""Model 3: zero-shot allergen classification with a hosted LLM (Groq API).

"Zero-shot" means the LLM is never trained on our data and is shown no example
dishes. It only receives the list of the 14 EU allergens and the dishes, and
has to answer from its general knowledge.

The free API allows only about 100 requests per day per model, so:
  - the LLM is scored on a fixed 500-dish sample of the test set, and
  - dishes are sent 10 at a time (one request classifies 10 dishes).
The TF-IDF baseline is scored on the same 500 dishes so the comparison is fair.

Setup:  put GROQ_API_KEY=... in a .env file (see .env.example).

    python -m src.llm_zeroshot --dry-run      # show the prompt, no API call
    python -m src.llm_zeroshot --limit 10     # quick test on 10 dishes
    python -m src.llm_zeroshot                # full 500-dish run + evaluation
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

from src.evaluate import EU_ALLERGENS, evaluate_baseline, evaluate_model, save_results

SEED = 42
SUBSET_SIZE = 500
BATCH_SIZE = 10
TEST_PATH = "data/processed/test_clean.parquet"
SUBSET_PATH = "data/llm_subset_ids.json"
PREDICTIONS_PATH = "reports/llm_zeroshot_predictions.csv"

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a food-safety assistant. You are given a numbered list of dishes. \
For each dish, decide which of the 14 allergens regulated by EU Regulation 1169/2011 it contains. \
Judge every dish on its own.

The 14 allergen labels are:
- gluten: cereals containing gluten (wheat, rye, barley, oats) and products made from them
- crustaceans: shrimp, prawns, crab, lobster, crayfish
- eggs
- fish
- peanuts
- soybeans: soy, soy sauce, tofu, edamame
- milk: milk and dairy products, including butter, cheese, cream and yogurt
- nuts: tree nuts such as almonds, walnuts, hazelnuts, pecans, cashews, pistachios
- celery: celery stalks, leaves, seeds and celeriac
- mustard
- sesame
- sulphites: sulphur dioxide and sulphites, e.g. in wine, vinegar and dried fruit
- lupin
- molluscs: clams, mussels, oysters, scallops, squid, octopus, snails

Reply with a JSON object of the form \
{"dishes": [{"id": 1, "allergens": ["label", ...]}, {"id": 2, "allergens": []}, ...]} \
with one entry per dish, using only the exact labels above. Include an allergen when an \
ingredient contains it, even if it is not named directly. Use an empty list if a dish \
contains none."""

# Other names the LLM might use, mapped to our label names.
LABEL_ALIASES = {
    "soy": "soybeans", "soya": "soybeans", "soybean": "soybeans",
    "tree nuts": "nuts", "tree_nuts": "nuts", "tree nut": "nuts", "nut": "nuts",
    "egg": "eggs", "peanut": "peanuts", "dairy": "milk", "wheat": "gluten",
    "crustacean": "crustaceans", "mollusc": "molluscs", "mollusks": "molluscs",
    "mollusk": "molluscs", "sulfites": "sulphites", "sulphite": "sulphites",
    "sulfite": "sulphites", "sesame seeds": "sesame", "lupine": "lupin",
}


def load_api_key():
    """Read GROQ_API_KEY from the environment or from a local .env file."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your key there."
        )
    return key


def make_subset(test_df, size=SUBSET_SIZE, seed=SEED):
    """Pick a reproducible stratified sample of row positions from the test set.

    Iterative stratification keeps each allergen's share close to its share in
    the full test set. Lupin is so rare (2 test dishes) that a 500-dish sample
    would contain none, which would make its score meaningless for every model,
    so the lupin dishes are always included.
    """
    from skmultilearn.model_selection import iterative_train_test_split

    labels = test_df[EU_ALLERGENS].to_numpy()
    positions = np.arange(len(test_df)).reshape(-1, 1)
    # Extra "no allergens" column, so allergen-free dishes are stratified too.
    # Without it the splitter under-samples them.
    strata = np.column_stack([labels, labels.sum(axis=1) == 0]).astype(int)

    # The splitter uses NumPy's global random state (same approach as download_data.py).
    random_state = np.random.get_state()
    np.random.seed(seed)
    try:
        _, _, chosen, _ = iterative_train_test_split(
            positions, strata, test_size=size / len(test_df)
        )
    finally:
        np.random.set_state(random_state)
    chosen = sorted(int(i) for i in chosen.ravel())

    # The splitter only gets close to the requested size, so randomly drop
    # (or add) a few dishes to land on exactly `size`.
    rng = np.random.RandomState(seed)
    if len(chosen) > size:
        chosen = sorted(int(i) for i in rng.choice(chosen, size=size, replace=False))
    elif len(chosen) < size:
        unused = sorted(set(range(len(test_df))) - set(chosen))
        extra = rng.choice(unused, size=size - len(chosen), replace=False)
        chosen = sorted(chosen + [int(i) for i in extra])

    # Swap in any allergen that ended up with zero positives.
    for column in range(labels.shape[1]):
        if labels[chosen, column].sum() == 0:
            missing = [int(i) for i in np.flatnonzero(labels[:, column]) if i not in chosen]
            for row in missing:
                # Replace the last chosen dish that has no allergens at all.
                no_allergen = [i for i in chosen if labels[i].sum() == 0]
                chosen.remove(no_allergen[-1])
                chosen.append(row)
    return sorted(chosen)


def load_subset(test_df):
    """Load the saved subset, or create and save it the first time."""
    if os.path.exists(SUBSET_PATH):
        with open(SUBSET_PATH, encoding="utf-8") as file:
            return json.load(file)["row_positions"]
    row_positions = make_subset(test_df)
    with open(SUBSET_PATH, "w", encoding="utf-8") as file:
        json.dump({
            "source": TEST_PATH,
            "seed": SEED,
            "n_dishes": len(row_positions),
            "row_positions": row_positions,
        }, file)
    return row_positions


def build_messages(dish_texts):
    """Build the chat messages for one request covering several dishes."""
    numbered = "\n".join(f"Dish {i}: {text}" for i, text in enumerate(dish_texts, start=1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": numbered},
    ]


def names_to_labels(names):
    """Turn a list of allergen names into 14 zeros and ones. Unknown names are ignored."""
    found = set()
    for name in names:
        name = str(name).strip().lower()
        name = LABEL_ALIASES.get(name, name)
        if name in EU_ALLERGENS:
            found.add(name)
    return [1 if allergen in found else 0 for allergen in EU_ALLERGENS]


def parse_reply(reply_text, n_dishes):
    """Turn the LLM's reply into one list of 14 labels per dish.

    Expects {"dishes": [{"id": 1, "allergens": [...]}, ...]}. A dish the reply
    leaves out, or a reply that is not valid JSON, gives None for that dish.
    """
    results = [None] * n_dishes
    try:
        entries = json.loads(reply_text)["dishes"]
    except (json.JSONDecodeError, TypeError, KeyError):
        return results
    if not isinstance(entries, list):
        return results

    for entry in entries:
        try:
            index = int(entry["id"]) - 1
            names = entry["allergens"]
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < n_dishes and isinstance(names, list):
            results[index] = names_to_labels(names)
    return results


def _seconds(duration):
    """Convert Groq's duration format (e.g. '14m24s', '5.3s', '120ms') to seconds."""
    total = 0.0
    for value, unit in re.findall(r"([\d.]+)(ms|h|m|s)", str(duration)):
        total += float(value) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total


def call_llm(dish_texts, api_key, model, max_retries=6):
    """Send one batch of dishes to the LLM. Returns (reply text, seconds taken, tokens used).

    The time covers only the successful request, not the waiting between
    retries when the free tier's rate limit is hit.
    """
    payload = {
        "model": model,
        "messages": build_messages(dish_texts),
        "temperature": 0,
        "seed": SEED,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
    }
    if model.startswith("openai/gpt-oss"):
        # These models "think" before answering; keep that short.
        payload["reasoning_effort"] = "low"
    headers = {"Authorization": f"Bearer {api_key}"}

    for attempt in range(max_retries):
        start = time.perf_counter()
        try:
            response = requests.post(API_URL, json=payload, headers=headers, timeout=120)
        except requests.RequestException as error:
            wait = 2 ** attempt
            print(f"  network error ({error}); retrying in {wait}s")
            time.sleep(wait)
            continue
        seconds = time.perf_counter() - start

        if response.status_code == 200:
            body = response.json()
            reply = body["choices"][0]["message"]["content"]
            tokens = body.get("usage", {}).get("total_tokens", 0)
            # Stay under the tokens-per-minute limit: if the next request would
            # not fit, wait until the allowance refills.
            remaining = float(response.headers.get("x-ratelimit-remaining-tokens", 1e9))
            if remaining < tokens * 1.2:
                time.sleep(_seconds(response.headers.get("x-ratelimit-reset-tokens", "0s")) + 0.5)
            return reply, seconds, tokens

        if response.status_code == 429 or response.status_code >= 500:
            wait = float(response.headers.get("retry-after", 2 ** attempt))
            if wait > 180:
                raise SystemExit(
                    f"Daily request limit reached (retry in {wait / 60:.0f} min). "
                    "Progress is saved; rerun the same command later to resume."
                )
            print(f"  HTTP {response.status_code}; waiting {wait:.0f}s")
            time.sleep(wait + 0.5)
            continue

        # Anything else (wrong key, unknown model name...) will not fix itself.
        raise SystemExit(f"API error {response.status_code}: {response.text[:300]}")

    raise SystemExit("Gave up after repeated rate-limit or network errors. Rerun to resume.")


def run_llm(df, row_positions, text_col, api_key, model, cache_path, batch_size=BATCH_SIZE):
    """Classify each dish, saving every answer so an interrupted run can resume."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                cache[record["row_position"]] = record

    todo = [i for i in row_positions if i not in cache]
    print(f"{len(row_positions) - len(todo)} dishes already done, {len(todo)} to go.")
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]

    with open(cache_path, "a", encoding="utf-8") as file:
        for count, batch in enumerate(batches, start=1):
            texts = [df[text_col].iloc[row] for row in batch]
            reply, seconds, tokens = call_llm(texts, api_key, model)
            labels = parse_reply(reply, len(batch))
            for row, dish_labels in zip(batch, labels):
                record = {
                    "row_position": row,
                    # None means the LLM's reply had no usable answer for this dish.
                    "labels": dish_labels,
                    # One request covers the whole batch, so share its cost equally.
                    "seconds": round(seconds / len(batch), 4),
                    "tokens": round(tokens / len(batch), 1),
                    "batch_size": len(batch),
                }
                cache[row] = record
                file.write(json.dumps(record) + "\n")
            file.flush()
            print(f"  request {count}/{len(batches)} done ({seconds:.1f}s, {tokens} tokens)")

    return [cache[i] for i in row_positions]


def main():
    parser = argparse.ArgumentParser(description="Zero-shot LLM allergen classifier.")
    parser.add_argument("--model", default=os.environ.get("GROQ_MODEL", DEFAULT_MODEL))
    parser.add_argument("--text-col", default="full_text",
                        choices=["full_text", "menu_only_text"])
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Dishes per API request.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N dishes of the subset (for testing).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the prompt for two dishes and exit without calling the API.")
    args = parser.parse_args()

    test_df = pd.read_parquet(TEST_PATH)
    row_positions = load_subset(test_df)
    print(f"Subset: {len(row_positions)} dishes from {TEST_PATH}")

    if args.dry_run:
        texts = [test_df[args.text_col].iloc[row] for row in row_positions[:2]]
        for message in build_messages(texts):
            print(f"\n--- {message['role']} ---\n{message['content']}")
        return

    if args.limit:
        row_positions = row_positions[:args.limit]

    api_key = load_api_key()
    safe_model = re.sub(r"[^a-zA-Z0-9]+", "-", args.model)
    cache_path = f"data/processed/llm_cache_{safe_model}_{args.text_col}.jsonl"
    records = run_llm(test_df, row_positions, args.text_col, api_key, args.model,
                      cache_path, args.batch_size)

    # A dish with no usable answer counts as "no allergens predicted".
    unanswered = sum(record["labels"] is None for record in records)
    y_true = test_df[EU_ALLERGENS].to_numpy()[row_positions]
    y_pred = np.array([record["labels"] or [0] * len(EU_ALLERGENS) for record in records])
    ms_per_dish = 1000 * float(np.mean([record["seconds"] for record in records]))
    tokens_per_dish = float(np.mean([record["tokens"] for record in records]))

    model_name = f"llm_zeroshot_{safe_model}"
    if args.text_col != "full_text":
        model_name += "_menu_only"

    # The LLM gives yes/no answers only, so there are no probabilities for ROC-AUC.
    overall, per_class = evaluate_model(model_name, y_true, y_pred,
                                        inference_ms_per_dish=ms_per_dish)

    print(f"\n=== {model_name} on {overall['n_dishes']} dishes ===")
    for key in ("macro_precision", "macro_recall", "macro_f1", "micro_f1",
                "exact_match", "inference_ms_per_dish"):
        print(f"{key:24s} {overall[key]}")
    print(f"{'tokens_per_dish':24s} {tokens_per_dish:.0f}")
    print(f"{'unanswered_dishes':24s} {unanswered}")
    print("\n", per_class.drop(columns=["model", "threshold", "roc_auc"]).to_string(index=False))

    if args.limit:
        print("\n--limit was used: this was a test run, nothing was saved to reports/.")
        return

    save_results(overall, per_class)

    predictions = pd.DataFrame(y_pred, columns=EU_ALLERGENS)
    predictions.insert(0, "row_position", row_positions)
    predictions["answered"] = [record["labels"] is not None for record in records]
    predictions["seconds"] = [record["seconds"] for record in records]
    predictions["tokens"] = [record["tokens"] for record in records]
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    # Score the baseline on the same dishes and the same text for a fair comparison.
    baseline_name = "tfidf_logreg_subset500"
    if args.text_col != "full_text":
        baseline_name += "_menu_only"
    base_overall, base_per_class = evaluate_baseline(
        data_path=TEST_PATH, text_col=args.text_col,
        model_name=baseline_name, row_ids=row_positions,
    )
    save_results(base_overall, base_per_class)
    print(f"\nBaseline on the same dishes: macro_f1 {base_overall['macro_f1']}, "
          f"{base_overall['inference_ms_per_dish']} ms/dish")
    print(f"Saved results to reports/ and predictions to {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
