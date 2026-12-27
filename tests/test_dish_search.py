import json
import unittest

import pandas as pd

from src.dish_search import DishSearch, is_basic, matches, words


def recipe(title, *ingredients):
    return {"title": title, "ingredients": json.dumps(ingredients),
            "ingredients_clean": json.dumps(ingredients)}


class DishSearchTest(unittest.TestCase):
    def setUp(self):
        self.search = DishSearch(pd.DataFrame([
            recipe("Big stew", "chicken", "rice", "eggs", "leeks", "beans", "corn"),
            recipe("Fried rice", "chicken breasts", "rice", "eggs", "soy sauce", "salt"),
            recipe("Plain rice", "rice", "water"),
            recipe("Fruit salad", "bananas", "mangoes"),
        ]))

    def test_dish_with_fewest_missing_ingredients_comes_first(self):
        results = self.search.search("chicken, rice, egg")
        self.assertEqual([r["title"] for r in results], ["Fried rice", "Big stew"])
        self.assertEqual(results[0]["coverage"], 0.75)  # 3 of 4: salt is not counted
        self.assertEqual(results[0]["missing"], ["soy sauce"])

    def test_top_limits_the_number_of_dishes(self):
        self.assertEqual(len(self.search.search("chicken, rice, egg", top=1)), 1)

    def test_no_ingredients_or_unknown_ones_give_no_dish(self):
        self.assertEqual(self.search.search(""), [])
        self.assertEqual(self.search.search("salt, water"), [])
        self.assertEqual(self.search.search("unicorn"), [])

    def test_other_products_do_not_match(self):
        def match(user, ingredient):
            return matches(set(words(user)), set(words(ingredient)))
        self.assertTrue(match("chicken", "boneless chicken breasts"))
        self.assertTrue(match("tomatoes", "1 tomato"))
        self.assertTrue(match("lemon", "lemon juice"))
        self.assertFalse(match("chicken", "chicken broth"))
        self.assertFalse(match("milk", "coconut milk"))
        self.assertFalse(match("egg", "eggplant"))

    def test_only_plain_oil_is_basic(self):
        self.assertTrue(is_basic("olive oil"))
        self.assertTrue(is_basic("salt and black pepper"))
        self.assertFalse(is_basic("sesame oil"))
        self.assertFalse(is_basic("red pepper"))


if __name__ == "__main__":
    unittest.main()
