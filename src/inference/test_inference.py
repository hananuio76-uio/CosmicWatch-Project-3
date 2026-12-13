
import unittest

import numpy as np

from src.inference.predict import AsteroidPredictor
from src.inference.batch_predict import BatchAsteroidPredictor


class TestAsteroidInference(unittest.TestCase):

    def setUp(self):
        self.predictor = AsteroidPredictor()
        self.batch_predictor = BatchAsteroidPredictor()

        self.valid_record = {
            "dist": 0.020,
            "dist_min": 0.019,
            "dist_max": 0.021,
            "h": 25.0,
            "year": 2025,
            "month": 6,
            "day": 15,
        }

    def test_valid_input(self):
        result = self.predictor.predict(
            self.valid_record
        )

        self.assertIn("predicted_v_rel", result)
        self.assertTrue(
            np.isfinite(result["predicted_v_rel"])
        )

    def test_missing_feature(self):
        record = self.valid_record.copy()
        del record["dist_min"]

        with self.assertRaisesRegex(
            ValueError,
            "Missing features",
        ):
            self.predictor.predict(record)

    def test_unexpected_feature(self):
        record = self.valid_record.copy()
        record["diameter"] = 100

        with self.assertRaisesRegex(
            ValueError,
            "Unexpected features",
        ):
            self.predictor.predict(record)

    def test_string_input(self):
        record = self.valid_record.copy()
        record["dist"] = "invalid"

        with self.assertRaisesRegex(
            TypeError,
            "must be numeric",
        ):
            self.predictor.predict(record)

    def test_invalid_month(self):
        record = self.valid_record.copy()
        record["month"] = 15

        with self.assertRaisesRegex(
            ValueError,
            "month must be between 1 and 12",
        ):
            self.predictor.predict(record)

    def test_invalid_day(self):
        record = self.valid_record.copy()
        record["day"] = 40

        with self.assertRaisesRegex(
            ValueError,
            "day must be between 1 and 31",
        ):
            self.predictor.predict(record)

    def test_nan_input(self):
        record = self.valid_record.copy()
        record["dist"] = np.nan

        with self.assertRaisesRegex(
            ValueError,
            "must be finite",
        ):
            self.predictor.predict(record)

    def test_infinite_input(self):
        record = self.valid_record.copy()
        record["dist"] = np.inf

        with self.assertRaisesRegex(
            ValueError,
            "must be finite",
        ):
            self.predictor.predict(record)

    def test_boolean_input(self):
        record = self.valid_record.copy()
        record["dist"] = True

        with self.assertRaisesRegex(
            TypeError,
            "not boolean",
        ):
            self.predictor.predict(record)

    def test_non_dictionary_input(self):
        with self.assertRaisesRegex(
            TypeError,
            "Input must be a dictionary",
        ):
            self.predictor.predict([0.020, 0.019])

    def test_empty_batch(self):
        with self.assertRaisesRegex(
            ValueError,
            "At least one asteroid record",
        ):
            self.batch_predictor.predict_batch([])

    def test_invalid_record_in_batch(self):
        valid_record = self.valid_record.copy()

        invalid_record = self.valid_record.copy()
        invalid_record["month"] = 15

        with self.assertRaisesRegex(
            ValueError,
            "index 1",
        ):
            self.batch_predictor.predict_batch([
                valid_record,
                invalid_record,
            ])

    def test_valid_batch(self):
        records = [
            self.valid_record.copy(),
            {
                "dist": 0.035,
                "dist_min": 0.033,
                "dist_max": 0.037,
                "h": 22.5,
                "year": 2025,
                "month": 8,
                "day": 20,
            },
        ]

        results = self.batch_predictor.predict_batch(records)

        self.assertEqual(len(results), 2)
        self.assertIn("predicted_v_rel", results.columns)

        self.assertTrue(
            np.isfinite(
                results["predicted_v_rel"].to_numpy()
            ).all()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
