"""
Analyze one local image with google-genai (Gemini 2.5 Flash) and print a structured JSON.
Schema:
{
  "issue_type": "",
  "object_part": "",
  "severity": "",
  "risk_flags": [],
  "evidence_standard_met": true,
  "justification": ""
}

Set GEMINI_API_KEY in the environment before running.
"""
import os
import json
import re
from pathlib import Path
from dotenv import load_dotenv

# Google GenAI SDK
from google import genai
from google.genai import types

load_dotenv()

def load_first_sample_image(repo_root: Path) -> tuple[str, Path]:
    ds = repo_root / "dataset"
    claims_csv = ds / "sample_claims.csv"
    if not claims_csv.exists():
        raise FileNotFoundError(f"{claims_csv} not found")
    import pandas as pd
    df = pd.read_csv(claims_csv)
    first = df.iloc[0]
    image_paths = [p.strip() for p in str(first.get("image_paths", "")).split(";") if p.strip()]
    if not image_paths:
        raise ValueError("no image paths in first sample row")
    csv_path = image_paths[0]
    # Resolve path: prefer repo-root relative path, otherwise fallback to dataset/<path>
    candidate1 = repo_root / csv_path
    candidate2 = ds / csv_path
    if candidate1.exists():
        resolved = candidate1
    else:
        resolved = candidate2
    return csv_path, resolved


def extract_json_from_text(text: str):
    """Robust JSON extractor.
    Handles:
    - direct JSON
    - JSON inside markdown code fences ```json ... ``` or ``` ... ```
    - first { ... } span in text (best-effort)
    Prints debug info when parsing fails.
    """
    if not text:
        print("extract_json_from_text: empty text")
        return None
    # Try direct parse
    try:
        return json.loads(text)
    except Exception as e:
        # store error for debugging
        direct_err = e
    # Try fenced code block with optional json language
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    if m:
        js = m.group(1)
        try:
            return json.loads(js)
        except Exception as e:
            print("extract_json_from_text: failed parsing JSON inside code fence:", e)
            print("candidate:", js[:500])
            # fall through
    # Fallback: find first { and last } and try that slice
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1]
        try:
            return json.loads(candidate)
        except Exception as e:
            print("extract_json_from_text: failed parsing candidate JSON slice:", e)
            print("candidate snippet:", candidate[:500])
    # Last resort: try to extract a JSON-like substring with regex (non-greedy)
    m2 = re.search(r"\{(?:[^{}]|\n)*\}", text, re.S)
    if m2:
        cand2 = m2.group(0)
        try:
            return json.loads(cand2)
        except Exception as e:
            print("extract_json_from_text: failed parsing regex-captured JSON:", e)
            print("candidate snippet:", cand2[:500])
    # nothing worked
    print("extract_json_from_text: all attempts failed; direct parse error:", getattr(direct_err, 'args', direct_err))
    print("extract_json_from_text: raw text preview:\n", (text[:1000] + '...') if len(text) > 1000 else text)
    return None


def analyze_image(image_path: Path) -> dict:
    """Analyze image with retry and optional fallback model.
    Returns the minimal JSON schema.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    # Upload the local file (Gemini Developer API file upload)
    file_ref = client.files.upload(file=str(image_path))

    # Simplified prompt for testing: request only minimal JSON keys
    prompt = (
        "Analyze the attached image and return ONLY JSON with keys: issue_type, object_part, severity. "
        "issue_type should be one of dent,scratch,crack,glass_shatter,broken_part,missing_part,torn_packaging,crushed_packaging,water_damage,stain,none,unknown. "
        "object_part should be a short token like 'rear_bumper' or 'screen' or 'unknown'. "
        "severity should be one of none,low,medium,high,unknown."
    )

    contents = [types.Part.from_text(text=prompt), file_ref]

    # Structured output schema using Pydantic to avoid truncation/formatting issues
    try:
        from pydantic import BaseModel, Field

        class MinimalOut(BaseModel):
            issue_type: str = Field(description="Issue type token")
            object_part: str = Field(description="Object part token")
            severity: str = Field(description="Severity token")

        schema = MinimalOut.model_json_schema()
    except Exception:
        schema = None

    # Retry configuration
    primary_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    alt_model = os.environ.get("GEMINI_ALT_MODEL")
    max_retries = int(os.environ.get("GENAI_MAX_RETRIES", "4"))
    base_backoff = float(os.environ.get("GENAI_BACKOFF_BASE", "1.0"))
    max_output_tokens = int(os.environ.get("GENAI_MAX_OUTPUT_TOKENS", "2048"))

    def try_model(model_name: str) -> tuple[bool, object]:
        # returns (success, resp_or_exception)
        attempt = 0
        while attempt <= max_retries:
            attempt += 1
            print(f"Using model: {model_name} (attempt {attempt}/{max_retries+1})")
            try:
                # prepare config; include structured response_json_schema if schema available
                if schema is not None:
                    # Use Pydantic-generated JSON Schema dict (safer for serialization)
                    schema_dict = schema
                    cfg = types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=max_output_tokens,
                        response_json_schema=schema_dict,
                    )
                else:
                    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_output_tokens)

                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=cfg,
                )
                # Print finish reason if available
                try:
                    if hasattr(resp, 'parts') and resp.parts:
                        fr = getattr(resp.parts[0], 'finish_reason', None)
                        print('finish_reason:', fr)
                except Exception:
                    pass
                return True, resp
            except Exception as e:
                err_str = str(e)
                # detect 503 and 429 indications
                status_code = getattr(e, 'status_code', None)
                is_503 = status_code == 503 or '503' in err_str or 'UNAVAILABLE' in err_str or 'Unavailable' in err_str
                is_429 = status_code == 429 or '429' in err_str or 'RESOURCE_EXHAUSTED' in err_str or 'RESOURCE_EXHAUSTED' in err_str

                # If 429 resource exhausted, try to extract retryDelay from the error details
                if is_429:
                    # Attempt to parse retry delay like "retryDelay': '56s'" or 'retryDelay': '56s'
                    import re
                    m = re.search(r"retryDelay[^0-9]*(\d+(?:\.\d+)?)s", err_str, re.I)
                    if m:
                        retry_seconds = float(m.group(1))
                        # add a small buffer
                        wait = min(max(1.0, retry_seconds + 2.0), 600.0)
                        print(f"Received 429 RESOURCE_EXHAUSTED; retrying after {wait:.1f}s (from retryDelay)")
                        import time
                        time.sleep(wait)
                        # continue to next attempt
                        if attempt <= max_retries:
                            continue
                    else:
                        # fallback to exponential backoff if no retryDelay
                        if attempt <= max_retries:
                            wait = base_backoff * (2 ** (attempt - 1))
                            import random, time
                            wait = wait * (0.8 + 0.4 * random.random())
                            print(f"Received 429 RESOURCE_EXHAUSTED; retrying after {wait:.1f}s (exponential backoff)")
                            time.sleep(wait)
                            continue
                        # else fall through

                # For 503-like errors, use backoff+retry
                if is_503:
                    if attempt <= max_retries:
                        wait = base_backoff * (2 ** (attempt - 1))
                        import random, time
                        wait = wait * (0.8 + 0.4 * random.random())
                        print(f"Received 503/unavailable; retrying after {wait:.1f}s")
                        time.sleep(wait)
                        continue

                # non-retryable or retries exhausted
                return False, e
        return False, Exception("Retries exhausted")

    # Try primary model
    ok, resp_or_err = try_model(primary_model)
    # If primary failed and alt_model provided, try alt
    if not ok and alt_model:
        print(f"Primary model {primary_model} failed; falling back to {alt_model}")
        ok2, resp_or_err2 = try_model(alt_model)
        if ok2:
            resp = resp_or_err2
        else:
            # both failed
            resp = resp_or_err2
    elif ok:
        resp = resp_or_err
    else:
        # no alt model and primary failed
        resp = resp_or_err

    # Attempt to extract text
    print("RAW_RESPONSE_OBJECT:", repr(resp))
    try:
        d = resp.to_dict()
        print("RAW_RESPONSE_TO_DICT:", json.dumps(d)[:2000])
    except Exception:
        # ignore if not available
        pass

    text = getattr(resp, "text", None)
    print("RESP.text:", repr(text)[:2000])
    if text is None:
        parts = getattr(resp, "parts", None)
        print("RESP.parts:", repr(parts)[:2000])
        if parts and len(parts) > 0:
            texts = []
            for p in parts:
                t = getattr(p, "text", None)
                if t:
                    texts.append(t)
            text = "\n".join(texts)
    if text is None:
        text = str(resp)
        print("RESP str fallback:", repr(text)[:2000])

    parsed = extract_json_from_text(text)
    if parsed is None:
        print("Parsing returned None; falling back to unknown schema")
    if parsed is None:
        parsed = {
            "issue_type": "unknown",
            "object_part": "unknown",
            "severity": "unknown",
            "risk_flags": [],
            "evidence_standard_met": False,
            "justification": text.strip()[:400]
        }

    out = {
        "issue_type": parsed.get("issue_type", "unknown"),
        "object_part": parsed.get("object_part", "unknown"),
        "severity": parsed.get("severity", "unknown"),
        "risk_flags": parsed.get("risk_flags", []) if isinstance(parsed.get("risk_flags", []), list) else [],
        "evidence_standard_met": bool(parsed.get("evidence_standard_met", False)),
        "justification": parsed.get("justification", ""),
        "raw_text": text,
        "raw_response_preview": None,
    }

    try:
        # attempt to include a small preview of resp.to_dict()
        try:
            out["raw_response_preview"] = resp.to_dict() if hasattr(resp, 'to_dict') else None
        except Exception:
            out["raw_response_preview"] = None
        client.close()
    except Exception:
        pass

    return out


def main():
    repo_root = Path(__file__).resolve().parents[1]
    csv_path, img = load_first_sample_image(repo_root)

    exists = img.exists()
    print(f"CSV path: {csv_path}")
    print(f"Resolved path: {img}")
    print(f"Exists: {exists}")

    if not exists:
        print("Image file not found; aborting upload to Gemini.")
        return

    result = analyze_image(img)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
