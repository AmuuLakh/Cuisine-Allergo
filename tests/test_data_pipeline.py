import unittest
import tempfile
from pathlib import Path

import pandas as pd

from data.download_data import extract_binary_labels, split_dataset
from src.preprocess import prepare_split


class DataPipelineTests(unittest.TestCase):
    def test_allergen_aliases_are_mapped(self):
        df = pd.DataFrame({
            "allergens_primary": [
                "['soy', 'tree_nuts']",
                "['gluten']",
            ]
        })

        labels = extract_binary_labels(df)

        self.assertEqual(labels.loc[0, "soybeans"], 1)
        self.assertEqual(labels.loc[0, "nuts"], 1)
        self.assertEqual(labels.loc[1, "gluten"], 1)

    def test_split_is_reproducible_balanced_and_disjoint(self):
        labels = ["['soy']"] * 10 + ["['gluten']"] * 10 + ["[]"] * 80
        df = pd.DataFrame({
            "row_id": range(100),
            "allergens_primary": labels,
        })

        first_split = split_dataset(df)
        second_split = split_dataset(df)

        self.assertEqual([len(part) for part in first_split], [80, 10, 10])
        for first, second in zip(first_split, second_split):
            self.assertListEqual(first["row_id"].tolist(), second["row_id"].tolist())
            self.assertGreater(first["allergens_primary"].str.contains("soy").sum(), 0)
            self.assertGreater(first["allergens_primary"].str.contains("gluten").sum(), 0)

        row_sets = [set(part["row_id"]) for part in first_split]
        self.assertFalse(row_sets[0] & row_sets[1])
        self.assertFalse(row_sets[0] & row_sets[2])
        self.assertFalse(row_sets[1] & row_sets[2])

    def test_preprocessing_uses_cleaned_ingredients_without_title(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "input.parquet"
            output_path = Path(temp_dir) / "output.parquet"
            pd.DataFrame({
                "recipe_id": [1],
                "title": ["Dish name must not be a model feature"],
                "ingredients": ['["2 cups flour", "1 egg"]'],
                "ingredients_clean": ['["Flour", "Eggs"]'],
                "allergens_primary": ["['eggs', 'gluten']"],
            }).to_parquet(input_path, index=False)

            prepare_split(input_path, output_path)
            result = pd.read_parquet(output_path)

        self.assertEqual(result.loc[0, "ingredients_only_text"], "flour, eggs")
        self.assertNotIn("dish name", result.loc[0, "ingredients_only_text"])
        self.assertIn("dish name must not be a model feature", result.loc[0, "full_text"])
        self.assertIn("ingredients: flour, egg", result.loc[0, "full_text"])


if __name__ == "__main__":
    unittest.main()
