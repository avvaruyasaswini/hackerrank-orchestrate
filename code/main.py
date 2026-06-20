"""
Analyze the first sample claim with image and user_claim text using Gemini 2.5 Flash.
Prints raw Gemini output and expanded JSON schema.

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

def load_first_sample_row(repo_root: Path) -> tuple[dict, list[Path]]:
    """Load first sample row and resolve image paths.
    Returns (row_dict, list_of_resolved_image_paths)
    """
    ds = repo_root / "dataset"
    claims_csv = ds / "sample_claims.csv"
    if not claims_csv.exists():
        raise FileNotFoundError(f"{claims_csv} not found")
    import pandas as pd
    df = pd.read_csv(claims_csv)
    first = df.iloc[0].to_dict()
    image_paths_str = str(first.get("image_paths", ""))
    image_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    if not image_paths:
        raise ValueError("no image paths in first sample row")
    
    resolved_paths = []
    for csv_path in image_paths:
        candidate1 = repo_root / csv_path
        candidate2 = ds / csv_path
        if candidate1.exists():
            resolved = candidate1
        else:
            resolved = candidate2
        resolved_paths.append(resolved)
    
    return first, resolved_paths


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


def analyze_claim(image_paths: list[Path], user_claim: str, claim_object: str) -> dict:
    """Analyze claim with images and user_claim text using expanded schema.
    Returns the full JSON schema with all required fields.
    """
    API_KEYS = [
        os.environ.get("GEMINI_API_KEY_1"),
        os.environ.get("GEMINI_API_KEY_2"),
        os.environ.get("GEMINI_API_KEY_3"),
        os.environ.get("GEMINI_API_KEY_4"),
        os.environ.get("GEMINI_API_KEY_5"),
    ]

    current_key = 0
    exhausted_keys = set()

    # DEBUG: Validate keys are loaded
    loaded_keys_count = sum(1 for k in API_KEYS if k is not None)
    print(f"[DEBUG] Loaded {loaded_keys_count}/5 API keys from environment")

    def get_next_available_key():
        """Get the next available key. Raises if all keys exhausted."""
        nonlocal current_key, exhausted_keys
        available = [i for i in range(len(API_KEYS)) if i not in exhausted_keys]
        if not available:
            raise Exception(
                f"All {len(API_KEYS)} Gemini API keys exhausted. "
                f"Tried keys: {sorted(exhausted_keys)}. "
                "Please wait and try again later, or add more API keys."
            )
        current_key = available[0]
        return API_KEYS[current_key]

    client = genai.Client(api_key=API_KEYS[current_key])
    print(f"[DEBUG] Initialized client with API key index {current_key + 1}/5")

    # Build prompt with both images and claim text
    prompt = f"""You are analyzing a damage claim for a {claim_object}.

USER CLAIM (chat transcript):
{user_claim}

TASK:
1. Analyze the submitted images to verify the claim
2. Determine if the images provide sufficient evidence
3. Identify the issue type, object part, and severity
4. Identify any risk flags in the images or claim
5. Return ONLY valid JSON (no markdown, no explanations)

REQUIRED OUTPUT FIELDS:
- evidence_standard_met (boolean): true if images are sufficient to evaluate the claim
- evidence_standard_met_reason (string): short reason for evidence decision
- risk_flags (string): semicolon-separated flags or "none" (options: blurry_image, cropped_or_obstructed, low_light_or_glare, wrong_angle, wrong_object, wrong_object_part, damage_not_visible, claim_mismatch, possible_manipulation, non_original_image, text_instruction_present, user_history_risk, manual_review_required)
- issue_type (string): one of: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown
- object_part (string): the relevant part of the {claim_object} (e.g., rear_bumper, screen, box, etc.)
- claim_status (string): one of: supported, contradicted, not_enough_information
- claim_status_justification (string): concise image-grounded explanation with image references
- supporting_image_ids (string): semicolon-separated image IDs (img_1, img_2, etc.) or "none"
- valid_image (boolean): true if the image set is usable for automated review
- severity (string): one of: none, low, medium, high, unknown

Return ONLY valid JSON."""

    # Build contents with text prompt and all image files
    # NOTE: This will be rebuilt for each key in try_model()

    # Create Pydantic schema for structured output
    try:
        from pydantic import BaseModel, Field

        class ClaimAnalysis(BaseModel):
            evidence_standard_met: bool = Field(description="Whether images are sufficient to evaluate the claim")
            evidence_standard_met_reason: str = Field(description="Reason for evidence decision")
            risk_flags: str = Field(description="Semicolon-separated risk flags or 'none'")
            issue_type: str = Field(description="Type of issue observed")
            object_part: str = Field(description="Relevant object part")
            claim_status: str = Field(description="Final decision: supported, contradicted, or not_enough_information")
            claim_status_justification: str = Field(description="Image-grounded explanation")
            supporting_image_ids: str = Field(description="Image IDs supporting decision; semicolon-separated or 'none'")
            valid_image: bool = Field(description="Whether image set is usable for automated review")
            severity: str = Field(description="Severity level")

        schema = ClaimAnalysis.model_json_schema()
    except Exception as e:
        print(f"Warning: Could not create Pydantic schema: {e}")
        schema = None

    # Retry configuration
    primary_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    alt_model = os.environ.get("GEMINI_ALT_MODEL")
    max_retries = int(os.environ.get("GENAI_MAX_RETRIES", "4"))
    base_backoff = float(os.environ.get("GENAI_BACKOFF_BASE", "1.0"))
    max_output_tokens = int(os.environ.get("GENAI_MAX_OUTPUT_TOKENS", "4096"))

    def try_model(model_name: str) -> tuple[bool, object]:
        nonlocal client, current_key
        attempt = 0
        while attempt <= max_retries:
            attempt += 1
            print(f"\nUsing model: {model_name} (attempt {attempt}/{max_retries+1})")
            try:
                # Upload all images with current key (re-uploads on key rotation)
                file_refs = []
                for img_path in image_paths:
                    file_ref = client.files.upload(file=str(img_path))
                    file_refs.append(file_ref)

                # Build contents with text prompt and all image files
                contents = [types.Part.from_text(text=prompt)]
                for file_ref in file_refs:
                    contents.append(file_ref)

                if schema is not None:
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
                try:
                    if hasattr(resp, 'parts') and resp.parts:
                        fr = getattr(resp.parts[0], 'finish_reason', None)
                        print('finish_reason:', fr)
                except Exception:
                    pass
                return True, resp
            except Exception as e:
                err_str = str(e)
                status_code = getattr(e, 'status_code', None)
                is_503 = status_code == 503 or '503' in err_str or 'UNAVAILABLE' in err_str or 'Unavailable' in err_str
                is_429 = status_code == 429 or '429' in err_str or 'RESOURCE_EXHAUSTED' in err_str
                is_403 = status_code == 403 or '403' in err_str or 'PERMISSION_DENIED' in err_str

                print(f"[DEBUG] Error on key {current_key + 1}/5: status_code={status_code}, is_403={is_403}, is_429={is_429}, is_503={is_503}")
                print(f"[DEBUG] Error message: {err_str[:200]}")

                if is_429:
                    import re, time, random
                    # Mark current key as exhausted and rotate
                    exhausted_keys.add(current_key)
                    available_keys = [i for i in range(len(API_KEYS)) if i not in exhausted_keys]

                    if available_keys:
                        next_key_idx = available_keys[0]
                        print(f"[DEBUG] 429 detected on key {current_key + 1}/5. Rotating to key {next_key_idx + 1}/5")
                        current_key = next_key_idx
                        client = genai.Client(api_key=API_KEYS[current_key])
                        print(f"[DEBUG] Created new client with key {current_key + 1}/5")
                        # Retry with fresh key immediately
                        continue
                    else:
                        # All keys exhausted
                        raise Exception(
                            f"All {len(API_KEYS)} Gemini API keys quota exhausted. "
                            f"Unable to continue processing. Please try again after quota resets."
                        )

                if is_403:
                    # Mark key as denied and rotate (same logic as 429)
                    exhausted_keys.add(current_key)
                    available_keys = [i for i in range(len(API_KEYS)) if i not in exhausted_keys]

                    if available_keys:
                        next_key_idx = available_keys[0]
                        print(f"[DEBUG] 403 PERMISSION_DENIED on key {current_key + 1}/5. Rotating to key {next_key_idx + 1}/5")
                        current_key = next_key_idx
                        client = genai.Client(api_key=API_KEYS[current_key])
                        print(f"[DEBUG] Created new client with key {current_key + 1}/5")
                        # Retry with fresh key immediately
                        continue
                    else:
                        # All keys denied
                        raise Exception(
                            f"All {len(API_KEYS)} Gemini API keys denied access (403 PERMISSION_DENIED). "
                            f"Check project configuration and API enablement."
                        )

                if is_503:
                    if attempt <= max_retries:
                        wait = base_backoff * (2 ** (attempt - 1))
                        import random, time
                        wait = wait * (0.8 + 0.4 * random.random())
                        print(f"Received 503/unavailable; retrying after {wait:.1f}s")
                        time.sleep(wait)
                        continue

                return False, e
        return False, Exception("Retries exhausted")

    # Try primary model
    ok, resp_or_err = try_model(primary_model)
    if not ok and alt_model:
        print(f"Primary model {primary_model} failed; falling back to {alt_model}")
        ok2, resp_or_err2 = try_model(alt_model)
        if ok2:
            resp = resp_or_err2
        else:
            resp = resp_or_err2
    elif ok:
        resp = resp_or_err
    else:
        resp = resp_or_err

    # Extract response text
    print("\n=== RAW GEMINI RESPONSE ===")
    print("RAW_RESPONSE_OBJECT:", repr(resp)[:1000])
    try:
        d = resp.to_dict()
        print("RAW_RESPONSE_TO_DICT:", json.dumps(d)[:2000])
    except Exception:
        pass

    text = getattr(resp, "text", None)
    print("RESP.text:", repr(text)[:2000] if text else "None")
    if text is None:
        parts = getattr(resp, "parts", None)
        if parts and len(parts) > 0:
            texts = []
            for p in parts:
                t = getattr(p, "text", None)
                if t:
                    texts.append(t)
            text = "\n".join(texts)
    if text is None:
        text = str(resp)

    # Parse JSON
    print("\n=== PARSING JSON ===")
    parsed = extract_json_from_text(text)
    if parsed is None:
        print("Parsing returned None; using default schema")
        parsed = {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": "Unable to parse response",
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": text.strip()[:400],
            "supporting_image_ids": "none",
            "valid_image": False,
            "severity": "unknown",
        }

    # Build final output
    out = {
        "evidence_standard_met": bool(parsed.get("evidence_standard_met", False)),
        "evidence_standard_met_reason": str(parsed.get("evidence_standard_met_reason", "")),
        "risk_flags": str(parsed.get("risk_flags", "none")),
        "issue_type": str(parsed.get("issue_type", "unknown")),
        "object_part": str(parsed.get("object_part", "unknown")),
        "claim_status": str(parsed.get("claim_status", "not_enough_information")),
        "claim_status_justification": str(parsed.get("claim_status_justification", "")),
        "supporting_image_ids": str(parsed.get("supporting_image_ids", "none")),
        "valid_image": bool(parsed.get("valid_image", False)),
        "severity": str(parsed.get("severity", "unknown")),
        "raw_gemini_text": text,
    }

    try:
        client.close()
    except Exception:
        pass

    return out


def main():
    repo_root = Path(__file__).resolve().parents[1]
    
    # Load first sample row
    print("=== LOADING FIRST SAMPLE ROW ===")
    row, image_paths = load_first_sample_row(repo_root)
    
    print(f"User ID: {row.get('user_id')}")
    print(f"Claim Object: {row.get('claim_object')}")
    print(f"Image Paths: {row.get('image_paths')}")
    print(f"Resolved Image Count: {len(image_paths)}")
    
    # Verify all images exist
    for img_path in image_paths:
        exists = img_path.exists()
        print(f"  {img_path.name}: {'✓' if exists else '✗'}")
        if not exists:
            print(f"ERROR: Image not found: {img_path}")
            return
    
    print(f"\nUser Claim:")
    print(f"---")
    print(row.get('user_claim', 'N/A'))
    print(f"---\n")
    
    # Analyze claim
    print("=== ANALYZING CLAIM WITH GEMINI ===")
    result = analyze_claim(
        image_paths=image_paths,
        user_claim=row.get('user_claim', ''),
        claim_object=row.get('claim_object', 'unknown')
    )
    
    # Print parsed JSON
    print("\n=== PARSED JSON OUTPUT ===")
    output = {
        "user_id": row.get('user_id'),
        "image_paths": row.get('image_paths'),
        "user_claim": row.get('user_claim'),
        "claim_object": row.get('claim_object'),
        "evidence_standard_met": result.get("evidence_standard_met"),
        "evidence_standard_met_reason": result.get("evidence_standard_met_reason"),
        "risk_flags": result.get("risk_flags"),
        "issue_type": result.get("issue_type"),
        "object_part": result.get("object_part"),
        "claim_status": result.get("claim_status"),
        "claim_status_justification": result.get("claim_status_justification"),
        "supporting_image_ids": result.get("supporting_image_ids"),
        "valid_image": result.get("valid_image"),
        "severity": result.get("severity"),
    }
    
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
