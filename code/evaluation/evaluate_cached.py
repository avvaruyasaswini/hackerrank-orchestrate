"""
Evaluate cached predictions with normalization.
Uses sample_eval_cache.json (from earlier Gemini calls) to avoid API quotas.
Applies normalization and compares both raw and normalized accuracy.
"""
import json
from pathlib import Path
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from normalizer import normalize_prediction


def evaluate_from_cache():
    """Evaluate cached predictions with normalization."""
    repo_root = Path(__file__).resolve().parents[2]
    ds = repo_root / "dataset"
    sample_csv = ds / "sample_claims.csv"
    cache_file = repo_root / "sample_eval_cache.json"

    if not cache_file.exists():
        print(f"Cache file not found: {cache_file}")
        return

    # Load CSV and cache
    df = pd.read_csv(sample_csv)
    with open(cache_file) as f:
        cache = json.load(f)

    print(f"Loaded {len(df)} sample claims")
    print(f"Loaded {len(cache)} cached predictions\n")

    # Fields to compare
    compare_fields = ["claim_status", "issue_type", "object_part", "severity"]

    # Results tracking
    predictions = []
    raw_matches = {field: 0 for field in compare_fields}
    normalized_matches = {field: 0 for field in compare_fields}
    raw_exact = 0
    normalized_exact = 0

    # Process each row
    total_rows = 0
    for idx, row in df.iterrows():
        user_id = row.get("user_id")
        image_paths_str = str(row.get("image_paths", ""))

        # Match against cache key pattern (cache uses image paths as key)
        cache_key = None
        for key in cache.keys():
            if user_id in key or any(img in key for img in image_paths_str.split(";")):
                cache_key = key
                break

        if cache_key is None:
            print(f"Row {idx} ({user_id}): No cache entry, skipping")
            continue

        total_rows += 1
        cached_result = cache[cache_key]

        # Convert cached result to normalized format
        result = {
            'claim_status': cached_result.get('claim_status', 'not_enough_information'),
            'issue_type': cached_result.get('issue_type', 'unknown'),
            'object_part': cached_result.get('object_part', 'unknown'),
            'severity': cached_result.get('severity', 'unknown'),
        }

        # Normalize prediction
        norm = normalize_prediction(
            result,
            user_claim=row.get("user_claim", ""),
            claim_object=row.get("claim_object", "unknown")
        )

        # Extract expected values
        expected = {field: str(row.get(field, "unknown")).strip() for field in compare_fields}
        raw_pred = {field: str(norm['raw'].get(field, "unknown")).strip() for field in compare_fields}
        normalized_pred = {field: str(norm['normalized'].get(field, "unknown")).strip() for field in compare_fields}

        # Track results
        row_result = {
            "user_id": user_id,
            "expected": expected,
            "raw_predicted": raw_pred,
            "normalized_predicted": normalized_pred,
            "raw_match": {},
            "normalized_match": {},
        }

        # Check raw field matches
        raw_all_match = True
        for field in compare_fields:
            match = expected[field] == raw_pred[field]
            row_result["raw_match"][field] = match
            if match:
                raw_matches[field] += 1
            else:
                raw_all_match = False

        # Check normalized field matches
        normalized_all_match = True
        for field in compare_fields:
            match = expected[field] == normalized_pred[field]
            row_result["normalized_match"][field] = match
            if match:
                normalized_matches[field] += 1
            else:
                normalized_all_match = False

        # Track exact matches
        if raw_all_match:
            raw_exact += 1
        if normalized_all_match:
            normalized_exact += 1

        predictions.append(row_result)

        # Print progress
        status = "BOTH" if raw_all_match and normalized_all_match else ("NORM" if normalized_all_match else "FAIL")
        print(f"[{total_rows:2d}] {user_id:15s} {status:8s} raw_issue={raw_pred['issue_type']:20s} norm_issue={normalized_pred['issue_type']:20s}")

    # Calculate accuracy
    raw_accuracy = {}
    normalized_accuracy = {}
    for field in compare_fields:
        if total_rows > 0:
            raw_accuracy[field] = round(100 * raw_matches[field] / total_rows, 2)
            normalized_accuracy[field] = round(100 * normalized_matches[field] / total_rows, 2)

    raw_exact_pct = round(100 * raw_exact / total_rows, 2) if total_rows > 0 else 0
    normalized_exact_pct = round(100 * normalized_exact / total_rows, 2) if total_rows > 0 else 0

    # Compile results
    results = {
        "summary": {
            "total_rows": total_rows,
            "raw_accuracy": {
                "exact_matches": raw_exact,
                "exact_match_percentage": raw_exact_pct,
                "field_accuracy": raw_accuracy,
            },
            "normalized_accuracy": {
                "exact_matches": normalized_exact,
                "exact_match_percentage": normalized_exact_pct,
                "field_accuracy": normalized_accuracy,
            },
            "improvement": {
                "exact_match_delta": normalized_exact - raw_exact,
                "exact_match_pct_delta": round(normalized_exact_pct - raw_exact_pct, 2),
            },
        },
        "field_matches": {
            "raw": raw_matches,
            "normalized": normalized_matches,
        },
        "all_predictions": predictions,
    }

    # Save results
    output_path = repo_root / "evaluation" / "sample_eval_results_normalized.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Print summary
    print("\n" + "="*80)
    print("EVALUATION RESULTS: RAW vs NORMALIZED PREDICTIONS")
    print("="*80)
    print(f"Total Rows Evaluated: {total_rows}\n")

    # Raw results
    print("RAW PREDICTIONS (from Gemini, as-is):")
    print(f"  Exact Matches (all 4 fields): {raw_exact}/{total_rows} ({raw_exact_pct}%)")
    print(f"  Field Accuracy:")
    for field in compare_fields:
        acc = raw_accuracy.get(field, 0)
        pct = "  " if field != "claim_status" else ""
        print(f"    {field:25s}: {raw_matches[field]:2d}/{total_rows} ({acc:6.2f}%)")

    # Normalized results
    print(f"\nNORMALIZED PREDICTIONS (after normalization rules applied):")
    print(f"  Exact Matches (all 4 fields): {normalized_exact}/{total_rows} ({normalized_exact_pct}%)")
    print(f"  Field Accuracy:")
    for field in compare_fields:
        acc = normalized_accuracy.get(field, 0)
        print(f"    {field:25s}: {normalized_matches[field]:2d}/{total_rows} ({acc:6.2f}%)")

    # Improvement
    print(f"\nIMPROVEMENT FROM NORMALIZATION:")
    print(f"  Exact Match: {raw_exact}/{total_rows} ({raw_exact_pct}%) -> {normalized_exact}/{total_rows} ({normalized_exact_pct}%)")
    print(f"               +{results['summary']['improvement']['exact_match_delta']} claims ({results['summary']['improvement']['exact_match_pct_delta']:+.2f}%)")
    for field in compare_fields:
        raw_acc = raw_accuracy.get(field, 0)
        norm_acc = normalized_accuracy.get(field, 0)
        delta = norm_acc - raw_acc
        print(f"  {field:25s}: {raw_acc:6.2f}% -> {norm_acc:6.2f}% ({delta:+.2f}%)")


    print(f"\nResults saved to: {output_path}")

    return results


if __name__ == "__main__":
    evaluate_from_cache()
