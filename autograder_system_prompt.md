# Autograder System Prompt (paste your content below)

Paste the complete autograder system prompt here. The CLI reads this file
at runtime and uses it as the system message for the grading call.

Requirements expected of the model output:
- Return ONLY a JSON array.
- Each item must be an object with keys:
  - question_number: integer
  - correctness_percent: integer (0–100)
  - explanation: string

You can include any additional grading policies, rubric instructions,
and examples above these constraints. Do not include code fences in the output.

