"""CLI tool: free-text → JSON schema → LLM grading

Strict CLI:
  python grade_cli.py --in INPUT.txt --out OUTPUT.json [--parse-model gpt-4o-mini] [--grade-model gpt-4o] [--trace]

Environment:
  OPENAI_API_KEY must be set (loaded from .env if present) for LLM calls.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    def load_dotenv(*_: Any, **__: Any) -> None:
        return None

import requests
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator, conint


DEFAULT_PARSE_MODEL = "gpt-4o-mini"
DEFAULT_GRADE_MODEL = "gpt-4o"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"


class CLIError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


# ==========================
# Pydantic models / schema
# ==========================

ALLOWED_TYPES = {"mcq", "numeric", "short", "essay", "code"}


def _coerce_tolerance(v: Any) -> Optional[float]:
    if v is None:
        return None
    # Already numeric
    if isinstance(v, (int, float)):
        val = float(v)
        # If value looks like a percent (e.g., 2), interpret as 2% → 0.02
        # Only do this when clearly > 1.0 and <= 100.0
        if val > 1.0 and val <= 100.0:
            return val / 100.0
        return val
    if isinstance(v, str):
        s = v.strip().lower()
        s = s.replace("±", "")
        # e.g., "2%", "2 percent", "2 percents"
        m = re.search(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*%", s)
        if m:
            return float(m.group(1)) / 100.0
        if "percent" in s or "percent" in s:
            m = re.search(r"([+-]?[0-9]+(?:\.[0-9]+)?)", s)
            if m:
                return float(m.group(1)) / 100.0
        # plain decimal string
        try:
            return float(s)
        except Exception:
            return None
    return None


class Question(BaseModel):
    id: int
    text: str
    reference_answers: List[str] = Field(min_length=1)
    type: str
    rubric: Optional[str] = None
    tolerance: Optional[float] = None
    units: Optional[str] = None

    @field_validator("type")
    @classmethod
    def _val_type(cls, v: str) -> str:
        if isinstance(v, str):
            vv = v.strip().lower()
            # normalize some common synonyms
            synonyms = {
                "multiple choice": "mcq",
                "multiple-choice": "mcq",
                "multichoice": "mcq",
            }
            vv = synonyms.get(vv, vv)
            if vv not in ALLOWED_TYPES:
                raise ValueError(f"type must be one of {sorted(ALLOWED_TYPES)}")
            return vv
        raise ValueError("type must be a string")

    @field_validator("reference_answers")
    @classmethod
    def _val_refanswers(cls, v: List[str]) -> List[str]:
        if not isinstance(v, list):
            raise ValueError("reference_answers must be a list of strings")
        out: List[str] = []
        for item in v:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
        if not out:
            raise ValueError("reference_answers cannot be empty")
        return out

    @field_validator("tolerance")
    @classmethod
    def _val_tol(cls, v: Any) -> Optional[float]:
        return _coerce_tolerance(v)

    @model_validator(mode="after")
    def _numeric_specifics(self) -> "Question":
        if self.type != "numeric":
            # Only numeric questions may have tolerance/units; drop them if present
            object.__setattr__(self, "tolerance", None)
            object.__setattr__(self, "units", None)
        return self


class StudentAnswer(BaseModel):
    id: int
    answer: str


class ParsedSchema(BaseModel):
    questions: List[Question]
    student_answers: List[StudentAnswer]


class GradingItem(BaseModel):
    question_number: int
    correctness_percent: conint(ge=0, le=100)  # type: ignore
    explanation: str


# ==========================
# Input handling
# ==========================


def read_text(path: Optional[str]) -> str:
    try:
        if not path:
            raise CLIError("--in is required and must point to a .txt file", 4)
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except CLIError:
        raise
    except Exception as e:  # pragma: no cover - IO
        raise CLIError(f"Failed reading input: {e}", 4)


# ==========================
# Deterministic parser (fast-path)
# ==========================


_RE_QID = re.compile(r"^\s*Question\s*ID\s*:\s*(\d+)\s*$", re.IGNORECASE)
_RE_TYPE = re.compile(r"^\s*Type\s*:\s*(.+?)\s*$", re.IGNORECASE)
_RE_QUESTION = re.compile(r"^\s*Question\s*:\s*(.*)$", re.IGNORECASE)
_RE_OPTIONS = re.compile(r"^\s*Options?\s*:\s*(.*)$", re.IGNORECASE)
_RE_REFANS = re.compile(r"^\s*Reference\s*Answers?\s*:\s*(.*)$", re.IGNORECASE)
_RE_TOL = re.compile(r"^\s*Tolerance\s*:\s*(.*)$", re.IGNORECASE)
_RE_UNITS = re.compile(r"^\s*Units\s*(Required)?\s*:\s*(.*)$", re.IGNORECASE)
_RE_RUBRIC = re.compile(r"^\s*Rubric\s*:\s*(.*)$", re.IGNORECASE)
_RE_SA_ID = re.compile(r"^\s*Student\s*Answer\s*ID\s*:\s*(\d+)\s*$", re.IGNORECASE)
_RE_SA_ANS = re.compile(r"^\s*Answer\s*:\s*(.*)$", re.IGNORECASE)


def _split_ref_answers(s: str) -> List[str]:
    # Split on semicolons, commas, or newlines; trim and keep non-empty
    raw = re.split(r"[;\n,]", s)
    out = [x.strip() for x in raw if x and x.strip()]
    return out


def try_parse_template_freeform(text: str) -> Optional[Dict[str, Any]]:
    """Parse a known plain-text template deterministically.

    Returns None if the structure doesn't match the expected template.
    """
    lines = [ln.rstrip("\n") for ln in text.splitlines()]
    i = 0
    questions: List[Dict[str, Any]] = []
    student_answers: List[Dict[str, Any]] = []

    def skip_blank(j: int) -> int:
        while j < len(lines) and not lines[j].strip():
            j += 1
        return j

    while i < len(lines):
        m_qid = _RE_QID.match(lines[i])
        m_sa = _RE_SA_ID.match(lines[i])
        if m_qid:
            # New question block
            qid = int(m_qid.group(1))
            i += 1
            q_type: Optional[str] = None
            q_text_lines: List[str] = []
            q_options_lines: List[str] = []
            q_refans_lines: List[str] = []
            q_tol: Optional[str] = None
            q_units: Optional[str] = None
            q_rubric_lines: List[str] = []

            # Read block until next question or student answer or EOF
            while i < len(lines):
                if _RE_QID.match(lines[i]) or _RE_SA_ID.match(lines[i]):
                    break
                if _RE_TYPE.match(lines[i]):
                    q_type = _RE_TYPE.match(lines[i]).group(1).strip()
                    i += 1
                    continue
                if _RE_QUESTION.match(lines[i]):
                    first = _RE_QUESTION.match(lines[i]).group(1)
                    q_text_lines.append(first)
                    i += 1
                    # capture subsequent lines until next key
                    while i < len(lines):
                        if any(
                            r.match(lines[i])
                            for r in (
                                _RE_OPTIONS,
                                _RE_REFANS,
                                _RE_RUBRIC,
                                _RE_TOL,
                                _RE_UNITS,
                                _RE_QID,
                                _RE_SA_ID,
                            )
                        ) or not lines[i].strip():
                            break
                        q_text_lines.append(lines[i])
                        i += 1
                    continue
                if _RE_OPTIONS.match(lines[i]):
                    first = _RE_OPTIONS.match(lines[i]).group(1)
                    q_options_lines.append(first)
                    i += 1
                    while i < len(lines):
                        if any(r.match(lines[i]) for r in (_RE_REFANS, _RE_RUBRIC, _RE_TOL, _RE_UNITS, _RE_QID, _RE_SA_ID)) or not lines[i].strip():
                            break
                        q_options_lines.append(lines[i])
                        i += 1
                    continue
                if _RE_REFANS.match(lines[i]):
                    first = _RE_REFANS.match(lines[i]).group(1)
                    q_refans_lines.append(first)
                    i += 1
                    while i < len(lines):
                        if any(r.match(lines[i]) for r in (_RE_RUBRIC, _RE_TOL, _RE_UNITS, _RE_QID, _RE_SA_ID)) or not lines[i].strip():
                            break
                        q_refans_lines.append(lines[i])
                        i += 1
                    continue
                if _RE_TOL.match(lines[i]):
                    q_tol = _RE_TOL.match(lines[i]).group(1).strip()
                    i += 1
                    continue
                if _RE_UNITS.match(lines[i]):
                    q_units = _RE_UNITS.match(lines[i]).group(2).strip()
                    i += 1
                    continue
                if _RE_RUBRIC.match(lines[i]):
                    first = _RE_RUBRIC.match(lines[i]).group(1)
                    q_rubric_lines.append(first)
                    i += 1
                    while i < len(lines):
                        if any(r.match(lines[i]) for r in (_RE_QID, _RE_SA_ID)):
                            break
                        if not lines[i].strip():
                            break
                        q_rubric_lines.append(lines[i])
                        i += 1
                    continue
                # unknown line inside question block; advance to avoid infinite loop
                i += 1

            # Build question object
            q_text = "\n".join([ln for ln in q_text_lines if ln is not None]).strip()
            if q_options_lines:
                opts = "\n".join(q_options_lines).strip()
                if opts:
                    q_text = (q_text + ("\n\n" if q_text else "") + "Options:\n" + opts).strip()

            refans_raw = "\n".join(q_refans_lines).strip()
            refans = _split_ref_answers(refans_raw) if refans_raw else []

            q_obj: Dict[str, Any] = {
                "id": qid,
                "text": q_text,
                "reference_answers": refans,
            }
            if q_type:
                q_obj["type"] = q_type
            if q_rubric_lines:
                q_obj["rubric"] = "\n".join(q_rubric_lines).strip()
            if q_tol:
                q_obj["tolerance"] = q_tol
            if q_units:
                q_obj["units"] = q_units

            # Basic completeness checks
            if not q_obj.get("type") or not q_obj.get("reference_answers") or not q_obj.get("text"):
                # Not enough info for deterministic path; bail out
                return None
            questions.append(q_obj)
            i = skip_blank(i)
            continue

        elif m_sa:
            # Student answer block
            sid = int(m_sa.group(1))
            i += 1
            ans_lines: List[str] = []
            if i < len(lines) and _RE_SA_ANS.match(lines[i]):
                first = _RE_SA_ANS.match(lines[i]).group(1)
                ans_lines.append(first)
                i += 1
                while i < len(lines):
                    if any(r.match(lines[i]) for r in (_RE_QID, _RE_SA_ID)) or not lines[i].strip():
                        break
                    ans_lines.append(lines[i])
                    i += 1
            student_answers.append({"id": sid, "answer": "\n".join(ans_lines).strip()})
            i = skip_blank(i)
            continue
        else:
            i += 1

    if not questions:
        return None
    # Validate minimally: ensure types are allowed-ish
    for q in questions:
        tv = q.get("type", "").strip().lower()
        synonyms = {
            "multiple choice": "mcq",
            "multiple-choice": "mcq",
            "multichoice": "mcq",
        }
        tv = synonyms.get(tv, tv)
        if tv not in ALLOWED_TYPES:
            return None
        q["type"] = tv

    return {"questions": questions, "student_answers": student_answers}


# ==========================
# LLM client helpers
# ==========================


def _extract_first_json(payload: str, expect_array: bool) -> Optional[str]:
    """Extract the first JSON object/array via bracket matching.

    Handles nested braces and quoted strings with escapes.
    """
    s = payload.strip()
    if not s:
        return None
    start_char = "[" if expect_array else "{"
    end_char = "]" if expect_array else "}"

    start = s.find(start_char)
    if start == -1:
        return None

    i = start
    depth = 0
    in_string = False
    escape = False
    while i < len(s):
        ch = s[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == start_char:
                depth += 1
            elif ch == end_char:
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
        i += 1
    return None


def _openai_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
    }
    if json_mode:
        # Use JSON mode when available. If the model rejects, caller will retry without it.
        body["response_format"] = {"type": "json_object"}

    resp = requests.post(OPENAI_API_URL, headers=headers, json=body, timeout=60)
    if resp.status_code >= 300:
        raise RuntimeError(f"OpenAI API error {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    try:
        content = data["choices"][0]["message"]["content"]
        return content
    except Exception as e:
        raise RuntimeError(f"Invalid API response structure: {e}")


def llm_json(
    system_prompt: str,
    user_prompt: str,
    model: str,
    *,
    expect_array: bool = False,
    trace: bool = False,
) -> Union[Dict[str, Any], List[Any]]:
    """Call LLM for JSON. Tries JSON mode first, then falls back to text + extraction.

    Returns a dict or list (depending on expect_array). Raises on failure.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise CLIError("OPENAI_API_KEY not set. Export it or create a .env file.", 4)

    last_error: Optional[str] = None
    # Attempt up to 3 times: JSON mode first, then two more relaxed attempts
    for attempt in range(3):
        use_json_mode = attempt == 0 and not expect_array  # json_object expects an object
        try:
            content = _openai_chat(api_key, model, system_prompt, user_prompt, json_mode=use_json_mode)
            if trace:
                print(f"[trace] raw LLM content (attempt {attempt+1}):\n{content}\n", file=sys.stderr)
            # Try direct JSON parse first
            try:
                parsed = json.loads(content)
                if expect_array and not isinstance(parsed, list):
                    raise ValueError("Expected a JSON array from model")
                if not expect_array and not isinstance(parsed, dict):
                    raise ValueError("Expected a JSON object from model")
                return parsed
            except Exception:
                # Extract first json object/array from text
                snippet = _extract_first_json(content, expect_array=expect_array)
                if not snippet:
                    raise ValueError("No JSON snippet found in model output")
                parsed2 = json.loads(snippet)
                if expect_array and not isinstance(parsed2, list):
                    raise ValueError("Expected array, got object")
                if not expect_array and not isinstance(parsed2, dict):
                    raise ValueError("Expected object, got array")
                return parsed2
        except CLIError:
            raise
        except Exception as e:
            last_error = str(e)
            # Soften the prompt for retries
            user_prompt = (
                user_prompt
                + "\n\nReturn ONLY valid JSON "
                + ("array" if expect_array else "object")
                + ", no code fences, no commentary."
            )
            continue
    raise RuntimeError(f"Failed to obtain valid JSON from model after retries. Last error: {last_error}")


# ==========================
# Validation helpers
# ==========================


def validate_to_schema(obj: Dict[str, Any]) -> Dict[str, Any]:
    parsed = ParsedSchema.model_validate(obj)
    # Normalize tolerance numeric and units for numeric only already handled by model
    return json.loads(parsed.model_dump_json())


def validate_grading_array(obj: Any) -> List[Dict[str, Any]]:
    if not isinstance(obj, list):
        raise ValidationError([{"loc": (), "msg": "Expected JSON array", "type": "type_error.list"}], GradingItem)  # type: ignore[arg-type]
    items = [GradingItem.model_validate(x) for x in obj]
    return [json.loads(it.model_dump_json()) for it in items]


# ==========================
# CLI flow
# ==========================


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Free-text → JSON → grade via OpenAI LLMs (strict CLI)")
    p.add_argument("--in", dest="in_path", required=True, help="Path to input .txt file (required)")
    p.add_argument("--out", dest="out_path", required=True, help="Path to output .json file (required)")
    p.add_argument("--parse-model", default=DEFAULT_PARSE_MODEL, help="Model for parsing (default gpt-4o-mini)")
    p.add_argument("--grade-model", default=DEFAULT_GRADE_MODEL, help="Model for grading (default gpt-4o)")
    p.add_argument("--trace", action="store_true", help="Log intermediate JSON/raw text to stderr")

    args = p.parse_args(argv)

    try:
        # Validate extensions per spec
        if not args.in_path.lower().endswith(".txt"):
            raise CLIError("--in must point to a .txt file", 4)
        if not args.out_path.lower().endswith(".json"):
            raise CLIError("--out must point to a .json file", 4)

        # 1) Load input text
        text = read_text(args.in_path)

        # 2) Deterministic fast-path
        parsed_obj: Optional[Dict[str, Any]] = try_parse_template_freeform(text)
        if parsed_obj is not None:
            if args.trace:
                print("[trace] Deterministic parser succeeded", file=sys.stderr)
        else:
            # 3) LLM parser
            try:
                with open("parser_prompt.txt", "r", encoding="utf-8") as f:
                    parser_system = f.read()
            except Exception as e:
                raise CLIError(f"Missing parser_prompt.txt: {e}", 4)

            # First attempt
            parsed_obj = llm_json(parser_system, text, args.parse_model, expect_array=False, trace=args.trace)  # type: ignore[assignment]

        # 4) Validate parser JSON (retry up to 2x with corrective hint)
        attempts = 0
        last_err: Optional[str] = None
        while attempts < 3:
            try:
                validated = validate_to_schema(parsed_obj)  # type: ignore[arg-type]
                break
            except ValidationError as ve:
                last_err = ve.json()
                attempts += 1
                if attempts >= 3:
                    raise CLIError(f"Parser JSON failed validation after retries: {last_err}", 2)
                # Re-ask parser with corrective message including validation errors
                try:
                    with open("parser_prompt.txt", "r", encoding="utf-8") as f:
                        parser_system = f.read()
                except Exception as e:
                    raise CLIError(f"Missing parser_prompt.txt: {e}", 4)
                corrective_user = (
                    text
                    + "\n\nThe previous JSON did not validate. Fix these issues:\n"
                    + last_err
                    + "\nReturn ONLY a single JSON object that matches the required schema."
                )
                parsed_obj = llm_json(parser_system, corrective_user, args.parse_model, expect_array=False, trace=args.trace)  # type: ignore[assignment]
        else:
            # defensive; should not get here
            raise CLIError("Validation loop failed unexpectedly", 2)

        if args.trace:
            print("[trace] Parser JSON:", file=sys.stderr)
            print(json.dumps(validated, ensure_ascii=False, indent=2), file=sys.stderr)

        # 5) Grader call
        try:
            with open("autograder_system_prompt.md", "r", encoding="utf-8") as f:
                grader_system = f.read()
        except Exception as e:
            raise CLIError(f"Missing autograder_system_prompt.md: {e}", 4)

        user_for_grader = json.dumps(validated, ensure_ascii=False)

        grader_out = llm_json(
            grader_system,
            user_for_grader + "\n\nReturn ONLY a JSON array with fields: question_number, correctness_percent (0-100), explanation.",
            args.grade_model,
            expect_array=True,
            trace=args.trace,
        )

        # 6) Validate grader JSON array (retry up to 2x)
        attempts_g = 0
        last_err_g: Optional[str] = None
        while attempts_g < 3:
            try:
                graded = validate_grading_array(grader_out)
                break
            except ValidationError as ve:
                last_err_g = ve.json()
                attempts_g += 1
                if attempts_g >= 3:
                    raise CLIError(f"Grader JSON failed validation after retries: {last_err_g}", 3)
                # Retry with corrective message
                grader_out = llm_json(
                    grader_system,
                    user_for_grader
                    + "\n\nThe previous grading JSON was invalid. Fix these issues and return ONLY a JSON array: \n"
                    + last_err_g,
                    args.grade_model,
                    expect_array=True,
                    trace=args.trace,
                )

        # 7) Output (write exactly one output file)
        output_text = json.dumps(graded, ensure_ascii=False, indent=2)
        try:
            with open(args.out_path, "w", encoding="utf-8") as f:
                f.write(output_text)
        except Exception as e:
            raise CLIError(f"Failed writing output file: {e}", 4)
        return 0

    except CLIError as ce:
        # Known error with exit code
        print(str(ce), file=sys.stderr)
        return ce.code
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 4
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
