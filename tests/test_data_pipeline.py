import unittest

import pandas as pd

from data.download_data import extract_binary_labels, split_dataset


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


if __name__ == "__main__":
    unittest.main()
