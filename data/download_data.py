import ast
import os
import pandas as pd
import numpy as np
from datasets import load_dataset
from skmultilearn.model_selection import iterative_train_test_split

# Fixed seed so everyone uses the same data splits
SEED = 42
DATASET_NAME = "omerfsahan/Restaurant_Menu_Ingredient_EU_Allergen_Dataset"
DATASET_REVISION = "179fafa1f0f6d022fe4dd86ba1b60fd56c4e7ffa"

# Official 14 EU Food Allergens
EU_ALLERGENS = [
    "gluten", "crustaceans", "eggs", "fish", "peanuts",
    "soybeans", "milk", "nuts", "celery", "mustard",
    "sesame", "sulphites", "lupin", "molluscs"
]

ALLERGEN_ALIASES = {
    "soy": "soybeans",
    "tree_nuts": "nuts",
}


def extract_binary_labels(df):
    """Return one 0/1 column for each EU allergen."""
    lower_cols = {column.lower(): column for column in df.columns}
    label_df = pd.DataFrame(0, index=df.index, columns=EU_ALLERGENS)

    if all(allergen in lower_cols for allergen in EU_ALLERGENS):
        for allergen in EU_ALLERGENS:
            label_df[allergen] = df[lower_cols[allergen]].fillna(0).astype(int)
        return label_df

    label_col = lower_cols.get("allergens_primary")
    if label_col is None:
        label_col = next(
            (column for column in df.columns if "allergen" in column.lower()),
            None
        )
    if label_col is None:
        raise ValueError("No allergen label column was found in the dataset.")

    for index, value in df[label_col].items():
        if value is None or (
            not isinstance(value, (list, tuple, set)) and pd.isna(value)
        ):
            continue
        try:
            values = ast.literal_eval(value) if isinstance(value, str) else value
        except (ValueError, SyntaxError):
            values = [value]

        if isinstance(values, str):
            values = [values]
        if not isinstance(values, (list, tuple, set)):
            values = [values]

        for value in values:
            name = str(value).strip().lower()
            name = ALLERGEN_ALIASES.get(name, name)
            if name in label_df.columns:
                label_df.loc[index, name] = 1

    return label_df


def split_dataset(df):
    """Create reproducible 80/10/10 splits while keeping labels balanced."""
    labels = extract_binary_labels(df)
    row_order = np.random.RandomState(SEED).permutation(len(df))
    features = row_order.reshape(-1, 1)
    targets = labels.iloc[row_order].to_numpy()

    # The iterative splitter uses NumPy's global random state.
    random_state = np.random.get_state()
    np.random.seed(SEED)
    try:
        train_rows, _, remaining_rows, remaining_labels = (
            iterative_train_test_split(features, targets, test_size=0.2)
        )
        val_rows, _, test_rows, _ = iterative_train_test_split(
            remaining_rows, remaining_labels, test_size=0.5
        )
    finally:
        np.random.set_state(random_state)

    train_df = df.iloc[train_rows.ravel()].copy()
    val_df = df.iloc[val_rows.ravel()].copy()
    test_df = df.iloc[test_rows.ravel()].copy()
    return train_df, val_df, test_df


def main():
    print(f"Downloading {DATASET_NAME} at revision {DATASET_REVISION} from Hugging Face...")
    ds = load_dataset(DATASET_NAME, revision=DATASET_REVISION)

    # Combine splits if dataset already comes pre-split, or take 'train'
    if len(ds.keys()) > 1:
        df = pd.concat([ds[split].to_pandas() for split in ds.keys()], ignore_index=True)
    else:
        first_split = list(ds.keys())[0]
        df = ds[first_split].to_pandas()

    print(f"Loaded {len(df)} rows.")
    print("Columns found in dataset:", list(df.columns))
    print("\nFirst 2 rows preview:")
    print(df.head(2))

    # Save raw copy locally (ignored by git)
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    df.to_parquet("data/raw/full_raw.parquet", index=False)

    # Save a tiny 20-row sample CSV that WILL be committed to GitHub
    df.head(20).to_csv("data/sample_menus.csv", index=False)
    print("\nSaved 20-row preview to data/sample_menus.csv")

    # Keep the rare allergen labels represented in all three splits.
    train_df, val_df, test_df = split_dataset(df)

    train_df.to_parquet("data/processed/train.parquet", index=False)
    val_df.to_parquet("data/processed/val.parquet", index=False)
    test_df.to_parquet("data/processed/test.parquet", index=False)

    print(f"\nSplits saved to data/processed/:")
    print(f"  Train: {len(train_df)} rows")
    print(f"  Val:   {len(val_df)} rows")
    print(f"  Test:  {len(test_df)} rows")


if __name__ == "__main__":
    main()