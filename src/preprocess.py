import re
import ast
import pandas as pd
from data.download_data import EU_ALLERGENS


def clean_text(text):
    """Clean menu/ingredient text based on EDA findings."""
    if pd.isna(text):
        return ""
    text = str(text)

    # If text looks like a Python list string e.g. "['milk', 'eggs']", join items cleanly
    if text.startswith("[") and text.endswith("]"):
        try:
            items = ast.literal_eval(text)
            if isinstance(items, list):
                text = ", ".join(str(i) for i in items)
        except (ValueError, SyntaxError):
            pass

    text = text.lower()
    # Remove HTML tags if any
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove standalone measurements/numbers (e.g., "8 oz.", "1/2") while keeping words
    text = re.sub(r"\b\d+([./]\d+)?\s*(oz|g|kg|ml|lb|lbs|tsp|tbsp|cup|cups)?\b", " ", text)
    # Remove brackets, quotes, and extra punctuation
    text = re.sub(r"[\[\]\"'()]", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_binary_labels(df):
    """Ensure all 14 EU allergens exist as clean 0/1 integer columns."""
    lower_cols = {c.lower(): c for c in df.columns}
    label_df = pd.DataFrame(0, index=df.index, columns=EU_ALLERGENS)

    matched = [lower_cols[a] for a in EU_ALLERGENS if a in lower_cols]
    if len(matched) >= 10:
        for a in EU_ALLERGENS:
            if a in lower_cols:
                label_df[a] = df[lower_cols[a]].fillna(0).astype(int)
        return label_df

    # Otherwise parse from combined allergen column
    label_col = [c for c in df.columns if "allergen" in c.lower()][0]
    for idx, val in df[label_col].items():
        val_str = str(val).lower()
        for allergen in EU_ALLERGENS:
            if allergen in val_str:
                label_df.loc[idx, allergen] = 1
    return label_df


def prepare_split(input_path, output_path):
    df = pd.read_parquet(input_path)

    # Clean title, description (if present), and ingredients
    title_col = "title" if "title" in df.columns else df.columns[1]
    ing_col = "ingredients" if "ingredients" in df.columns else df.columns[2]

    clean_title = df[title_col].apply(clean_text)
    clean_ing = df[ing_col].apply(clean_text)

    if "description" in df.columns:
        clean_desc = df["description"].apply(clean_text)
        menu_only = (clean_title + " - " + clean_desc).str.strip(" -")
    else:
        menu_only = clean_title

    full_text = (menu_only + " | ingredients: " + clean_ing).str.strip()

    labels = extract_binary_labels(df)

    out_df = pd.DataFrame({
        "menu_only_text": menu_only,
        "full_text": full_text
    })
    out_df = pd.concat([out_df, labels], axis=1)

    # Remove empty rows
    out_df = out_df[out_df["full_text"].str.len() > 2].reset_index(drop=True)
    out_df.to_parquet(output_path, index=False)
    print(f"Saved cleaned dataset to {output_path} ({len(out_df)} rows)")


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        prepare_split(
            f"data/processed/{split}.parquet",
            f"data/processed/{split}_clean.parquet"
        )