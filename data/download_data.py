import os
import json
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# Fixed seed so Amisha, Abdullah, and Shreya get the exact same data splits
SEED = 42
DATASET_NAME = "omerfsahan/Restaurant_Menu_Ingredient_EU_Allergen_Dataset"

# Official 14 EU Food Allergens
EU_ALLERGENS = [
    "gluten", "crustaceans", "eggs", "fish", "peanuts",
    "soybeans", "milk", "nuts", "celery", "mustard",
    "sesame", "sulphites", "lupin", "molluscs"
]


def main():
    print(f"Downloading {DATASET_NAME} from Hugging Face...")
    ds = load_dataset(DATASET_NAME)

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

    # Create reproducible 80% Train / 10% Val / 10% Test splits
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED)

    train_df.to_parquet("data/processed/train.parquet", index=False)
    val_df.to_parquet("data/processed/val.parquet", index=False)
    test_df.to_parquet("data/processed/test.parquet", index=False)

    print(f"\nSplits saved to data/processed/:")
    print(f"  Train: {len(train_df)} rows")
    print(f"  Val:   {len(val_df)} rows")
    print(f"  Test:  {len(test_df)} rows")


if __name__ == "__main__":
    main()