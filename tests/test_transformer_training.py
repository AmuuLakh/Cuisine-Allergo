import unittest

from src.train_transformer import calibrate_thresholds, compute_positive_weights


class TransformerTrainingTests(unittest.TestCase):
    def test_positive_weights_reflect_class_imbalance(self):
        labels = [[1, 0], [1, 0], [0, 1], [0, 0]]
        self.assertEqual(compute_positive_weights(labels), [1.0, 3.0])

    def test_thresholds_prioritize_recall_for_rare_classes(self):
        labels = [[1, 1], [1, 0], [0, 0], [0, 0]]
        probabilities = [[0.9, 0.7], [0.2, 0.4], [0.8, 0.6], [0.1, 0.3]]
        thresholds = calibrate_thresholds(labels, probabilities)
        self.assertLessEqual(thresholds[0], 0.2)
        self.assertEqual(thresholds[1], 0.7)

    def test_class_without_validation_positives_uses_neutral_threshold(self):
        self.assertEqual(calibrate_thresholds([[0], [0]], [[0.9], [0.1]]), [0.5])

    def test_threshold_calibration_matches_exhaustive_search_with_ties(self):
        labels = [[1, 0], [0, 1], [1, 0], [0, 0]]
        probabilities = [[0.8, 0.3], [0.8, 0.7], [0.4, 0.7], [0.4, 0.3]]
        expected = []
        for column in range(2):
            positives = sum(bool(row[column]) for row in labels)
            candidates = sorted({
                0.0, 0.5, 1.0, *(row[column] for row in probabilities)
            })
            best = (-1.0, -1.0, 0.5)
            for threshold in candidates:
                true_positives = sum(
                    bool(labels[row][column])
                    and probabilities[row][column] >= threshold
                    for row in range(len(labels))
                )
                predicted = sum(
                    probabilities[row][column] >= threshold
                    for row in range(len(labels))
                )
                precision = true_positives / predicted if predicted else 0.0
                recall = true_positives / positives
                denominator = 4 * precision + recall
                f2 = 5 * precision * recall / denominator if denominator else 0.0
                best = max(best, (f2, recall, -threshold))
            expected.append(-best[2])
        self.assertEqual(calibrate_thresholds(labels, probabilities), expected)

    def test_invalid_shapes_raise_clear_errors(self):
        with self.assertRaises(ValueError):
            compute_positive_weights([[1, 0], [0]])
        with self.assertRaises(ValueError):
            calibrate_thresholds([[1]], [[0.8, 0.2]])


if __name__ == "__main__":
    unittest.main()
