import unittest

import package_emotion_review as package


class PackageTests(unittest.TestCase):
    def test_accepts_only_verified_training_rows(self):
        training = [{"id": "fer/1", "hash": "hash", "truth": 1}]
        queue = {"labels_changed": False, "rows": [{"id": "fer/1", "hash": "hash", "role": "train", "existing_label": "disgust"}]}
        self.assertEqual(package.verify_queue(queue, training), training)
        for key, bad in [("role", "test"), ("hash", "other"), ("existing_label", "fear")]:
            saved = queue["rows"][0][key]
            queue["rows"][0][key] = bad
            with self.assertRaises(ValueError):
                package.verify_queue(queue, training)
            queue["rows"][0][key] = saved

    def test_rejects_duplicate_and_unknown_rows(self):
        entry = {"id": "x", "hash": "h", "role": "train", "existing_label": "anger"}
        for rows in ([entry], [entry, entry]):
            with self.assertRaises(ValueError):
                package.verify_queue({"labels_changed": False, "rows": rows}, [] if len(rows) == 1 else [{"id": "x", "hash": "h", "truth": 0}])

    def test_embedded_json_cannot_close_script(self):
        html = package.review_html([{"id": "</script><script>bad()</script>", "image": "faces/0001.jpg"}])
        self.assertNotIn("<script>bad()", html)
        self.assertIn("\\u003c/script>", html)
        self.assertIn("textContent", html)
        self.assertIn("reviewed_label", html)


if __name__ == "__main__":
    unittest.main()
