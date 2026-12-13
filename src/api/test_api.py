
import unittest

from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


class TestCosmicWatchAPI(unittest.TestCase):

    def setUp(self):
        self.valid_record = {
            "dist": 0.020,
            "dist_min": 0.019,
            "dist_max": 0.021,
            "h": 25.0,
            "year": 2025,
            "month": 6,
            "day": 15,
        }

    def test_root_endpoint(self):
        response = client.get("/")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["project"], "CosmicWatch")
        self.assertEqual(data["version"], "1.0.0")

    def test_health_endpoint(self):
        response = client.get("/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["scaler_loaded"])

    def test_model_info_endpoint(self):
        response = client.get("/model-info")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["architecture"], [128, 64])
        self.assertEqual(data["dropout_rate"], 0.1)
        self.assertEqual(data["target"], "v_rel")

        self.assertIn("test_metrics", data)

    def test_single_prediction(self):
        response = client.post(
            "/predict",
            json=self.valid_record,
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertTrue(data["success"])
        self.assertIn("prediction", data)

        self.assertGreater(
            data["prediction"],
            0,
        )

    def test_batch_prediction(self):
        second_record = {
            "dist": 0.035,
            "dist_min": 0.033,
            "dist_max": 0.037,
            "h": 22.5,
            "year": 2025,
            "month": 8,
            "day": 20,
        }

        response = client.post(
            "/predict/batch",
            json={
                "records": [
                    self.valid_record,
                    second_record,
                ]
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertTrue(data["success"])
        self.assertEqual(data["total_records"], 2)
        self.assertEqual(len(data["predictions"]), 2)

    def test_invalid_month(self):
        record = self.valid_record.copy()
        record["month"] = 15

        response = client.post(
            "/predict",
            json=record,
        )

        self.assertEqual(response.status_code, 422)

    def test_missing_feature(self):
        record = self.valid_record.copy()
        del record["dist_min"]

        response = client.post(
            "/predict",
            json=record,
        )

        self.assertEqual(response.status_code, 422)

    def test_unexpected_feature(self):
        record = self.valid_record.copy()
        record["diameter"] = 100

        response = client.post(
            "/predict",
            json=record,
        )

        self.assertEqual(response.status_code, 422)

    def test_empty_batch(self):
        response = client.post(
            "/predict/batch",
            json={
                "records": []
            },
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
