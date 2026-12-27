"""Find dishes that can be cooked with the ingredients someone has.

No model is trained here. Every recipe in the dataset is ranked by the share of
its ingredients the user already has: 4 out of 5 (80%) comes before 4 out of 10
(40%). The app then sends the chosen dish to the fine-tuned Transformer, which
predicts its allergens.

Try it from the project folder:

    python -m src.dish_search "egg, chicken, rice"
"""

import json
import re
import sys

import numpy as np
import pandas as pd

RECIPES_PATH = "data/raw/full_raw.parquet"  # written by data/download_data.py

# Almost every kitchen has these, so they never count as missing.
# Other oils (sesame, peanut...) do count, because they can carry allergens.
BASICS = {"salt", "pepper", "water", "oil"}
BASIC_DESCRIPTIONS = {"black", "white", "ground", "freshly", "sea", "kosher", "table", "cold",
                      "warm", "boiling", "coarse", "fine", "spray", "olive", "vegetable", "canola", "cooking", "and"}

# Words that turn an ingredient into another product: "chicken broth" is not
# chicken, "coconut milk" is not milk. An ingredient containing one of these
# words only matches if the user typed that word too.
OTHER_PRODUCT = {
    "soup", "broth", "stock", "bouillon", "gravy", "sauce", "paste", "powder", "seasoning", "mix",
    "vinegar", "wine", "flour", "starch", "noodle", "ramen", "pasta", "cracker", "crumb", "bread",
    "chip", "cereal", "krispy", "cake", "cooky", "pudding", "chocolate", "sausage", "oil", "extract",
    "salt", "dressing", "butter", "cream", "coconut", "almond", "peanut", "soy", "oat", "substitute",
    "condensed", "evaporated", "wrapper", "toast", "salsa", "spice", "juice",
}


def words(text):
    """Lower-case words in the singular: "Large Eggs" -> ["large", "egg"]."""
    result = []
    for word in re.findall(r"[a-z]+", str(text).lower()):
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"        # berries -> berry
        elif word.endswith("oes"):
            word = word[:-2]              # tomatoes -> tomato
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]              # eggs -> egg
        result.append(word)
    return result


def is_basic(ingredient):
    """True for salt, pepper, water and plain cooking oil."""
    found = set(words(ingredient))
    return bool(found & BASICS) and found <= BASICS | BASIC_DESCRIPTIONS


def matches(user_words, ingredient_words):
    """Does what the user has cover this recipe ingredient?"""
    if not user_words <= ingredient_words:
        return False
    other_product = (ingredient_words & OTHER_PRODUCT) - user_words
    if user_words & {"lemon", "lime", "orange"}:
        other_product.discard("juice")  # someone who has a lemon has lemon juice
    return not other_product


class DishSearch:
    """Holds all recipes in a form that can be searched quickly."""

    def __init__(self, recipes):
        """recipes: table with the columns title, ingredients and ingredients_clean."""
        self.recipes = recipes.reset_index(drop=True)
        self.lists = []
        for value in self.recipes["ingredients_clean"]:
            items = json.loads(value) if isinstance(value, str) else list(value)
            # Same ingredient twice counts once; basics are left out.
            self.lists.append([i for i in dict.fromkeys(items) if words(i) and not is_basic(i)])

        # Every different ingredient gets a number, so that a search compares the
        # user's words with each ingredient once, not once per recipe.
        numbers = {}
        flat = [numbers.setdefault(i, len(numbers)) for items in self.lists for i in items]
        self.ingredient_words = [set(words(i)) for i in numbers]
        self.flat_ingredient = np.array(flat, dtype=int)
        self.sizes = np.array([len(items) for items in self.lists])
        self.flat_recipe = np.repeat(np.arange(len(self.lists)), self.sizes)

    def search(self, user_ingredients, top=10):
        """Return the best dishes, best first.

        user_ingredients: text separated by commas or new lines.
        Each result has: title, ingredients (original text), have, missing, coverage.
        """
        wanted = [set(words(part)) for part in re.split(r"[,;\n]", user_ingredients)]
        wanted = [w for i, w in enumerate(wanted) if w and w not in wanted[:i]]
        wanted = [w for w in wanted if not w <= BASICS]
        if not wanted:
            return []

        n = len(self.lists)
        covered = np.zeros(len(self.flat_ingredient), dtype=bool)
        used = np.zeros(n, dtype=int)  # how many of the user's ingredients each recipe uses
        for user_words in wanted:
            hit = np.array([matches(user_words, w) for w in self.ingredient_words])
            hit = hit[self.flat_ingredient]
            covered |= hit
            used += np.bincount(self.flat_recipe[hit], minlength=n) > 0
        have = np.bincount(self.flat_recipe[covered], minlength=n)
        coverage = have / np.maximum(self.sizes, 1)

        # A dish must use at least half of the user's ingredients, and at least two
        # if they gave two. Without this, garlic rice would be a "100%" match for
        # anyone who typed rice, garlic, chicken, tomatoes and onions.
        at_least = max(min(2, len(wanted)), int(np.ceil(len(wanted) / 2)))
        possible = np.flatnonzero((used >= at_least) & (self.sizes >= 2))
        # Highest coverage first; for equal coverage, the dish using more of them.
        order = possible[np.lexsort((-used[possible], -coverage[possible]))]

        starts = np.concatenate([[0], np.cumsum(self.sizes)])
        results, titles = [], set()
        for i in order:
            title = re.sub(r"'S\b", "'s", str(self.recipes["title"].iloc[i]).strip())
            if title.lower() in titles:
                continue
            titles.add(title.lower())
            flags = covered[starts[i]:starts[i + 1]]
            results.append({
                "title": title,
                "ingredients": self.recipes["ingredients"].iloc[i],
                "have": [x for x, ok in zip(self.lists[i], flags) if ok],
                "missing": [x for x, ok in zip(self.lists[i], flags) if not ok],
                "coverage": float(coverage[i]),
            })
            if len(results) == top:
                break
        return results


def load_search(path=RECIPES_PATH):
    return DishSearch(pd.read_parquet(path, columns=["title", "ingredients", "ingredients_clean"]))


def main():
    query = " ".join(sys.argv[1:]) or "egg, chicken, rice"
    for dish in load_search().search(query):
        print(f"{dish['coverage']:4.0%}  {dish['title']}  | missing: {', '.join(dish['missing']) or 'nothing'}")


if __name__ == "__main__":
    main()
