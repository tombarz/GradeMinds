import json
import unittest

import grade_cli as cli


SAMPLE = """
Question ID: 3
Type: short
Question: Define "overfitting" in machine learning.

Reference Answers: A model fits noise/idiosyncrasies of the training data; performs well on training but poorly on unseen data; poor generalization
Rubric:
- 100%: mentions memorizing/noise + poor generalization (both ideas).
- 70–90%: one core idea stated clearly.
- ≤50%: vague or incorrect.

Student Answer ID: 1
Answer: Overfitting occurs when a model memorizes noise and idiosyncrasies of the training data, so it performs poorly on unseen examples.
""".strip()


class SmokeTest(unittest.TestCase):
    def test_deterministic_parser(self):
        obj = cli.try_parse_template_freeform(SAMPLE)
        self.assertIsNotNone(obj)
        validated = cli.validate_to_schema(obj)
        self.assertIn("questions", validated)
        self.assertIn("student_answers", validated)
        self.assertEqual(len(validated["questions"]), 1)
        self.assertEqual(len(validated["student_answers"]), 1)


if __name__ == "__main__":
    unittest.main()

