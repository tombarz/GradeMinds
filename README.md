# Grade CLI: Free-text → JSON → Grade (Strict CLI)

Command-line tool that:
- Parses free-form exam/assessment text (English/Hebrew) into a strict JSON schema.
- Calls an LLM with your Autograder System Prompt to grade per question.
- Writes exactly one output file: the grader’s JSON array.

## Setup

- Set `OPENAI_API_KEY` (or create a `.env` file):

```bash
export OPENAI_API_KEY=sk-...   # macOS/Linux
setx OPENAI_API_KEY "sk-..."   # Windows (new shell required)
```

Or in a `.env` file at the repo root:

```
OPENAI_API_KEY=sk-...
```

- Install dependencies:

```bash
pip install -r requirements.txt
```

- Paste your full autograder system prompt into `autograder_system_prompt.md`.

## Usage

Strict CLI (input file is required .txt; output file is required .json):

```bash
python grade_cli.py --in samples/free_text.txt --out result.json [--parse-model gpt-4o-mini] [--grade-model gpt-4o] [--trace]
```

Flags:
- `--in` (required): path to a single `.txt` file.
- `--out` (required): path to a single `.json` file to write.
- `--parse-model` (default `gpt-4o-mini`)
- `--grade-model` (default `gpt-4o`)
- `--trace` (optional): log intermediate artifacts (parser JSON, model raw text) to stderr.

Exit codes:
- `0` success
- `2` parser JSON invalid after retries
- `3` grader JSON invalid after retries
- `4` IO/config error

## Sample free text

You can paste text like the following into a file and test:

```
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

Student Answer ID: 2
Answer: Overfitting is when a model generalizes better than on training and gets higher accuracy on new data.

Student Answer ID: 3
Answer: Overfitting is when performance is good on training but notably worse on validation.
```

Behavior:
- The CLI first tries a deterministic parse for known templates. Otherwise it calls the parser model (default `gpt-4o-mini`) using `parser_prompt.txt` as the system prompt, validates to the schema, then sends the validated JSON to the grader model (default `gpt-4o`) with your `autograder_system_prompt.md` as the system message and writes a JSON array with per-question grades to the output path.

## Notes

- The parser prompt is stored in `parser_prompt.txt` and loaded at runtime.
- The autograder system prompt must be placed in `autograder_system_prompt.md`.
- For numeric questions, tolerance forms like `±2%` or `2 percent` are normalized to decimals (`0.02`).
- The tool supports UTF-8 input/output and handles Hebrew text.
