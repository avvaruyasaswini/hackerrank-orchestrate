"""
Batch evaluation on sample_claims.csv with normalization.
For each row, analyze the claim, normalize predictions, and compare against labeled values.
Tracks both raw and normalized accuracy.
Saves to evaluation/sample_eval_results.json.
"""
import os
import json
import sys
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd

# Add parent to path to import main module
sys.path.insert(0, str(Path(__file__).parent.parent))
from main import analyze_claim
from normalizer import normalize_prediction

load_dotenv()


def evaluate_sample_claims():
    """Process all sample claims, normalize predictions, and compare against expected values."""
    repo_root = Path(__file__).resolve().parents[2]
    ds = repo_root / "dataset"
    sample_csv = ds / "sample_claims.csv"

    if not sample_csv.exists():
        raise FileNotFoundError(f"{sample_csv} not found")

    # Load sample claims
    df = pd.read_csv(sample_csv)
    print(f"Loaded {len(df)} sample claims from {sample_csv}")

    # Fields to compare
    compare_fields = ["claim_status", "issue_type", "object_part", "severity"]

    # Results tracking - separate raw and normalized
    predictions = []
    raw_matches = {field: 0 for field in compare_fields}
    normalized_matches = {field: 0 for field in compare_fields}
    raw_exact = 0
    normalized_exact = 0
    total_rows = len(df)

    # Process each row
    for idx, row in df.iterrows():
        user_id = row.get("user_id")
        image_paths_str = str(row.get("image_paths", ""))
        image_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]

        # Resolve image paths
        resolved_paths = []
        for csv_path in image_paths:
            candidate1 = repo_root / csv_path
            candidate2 = ds / csv_path
            if candidate1.exists():
                resolved = candidate1
            else:
                resolved = candidate2
            resolved_paths.append(resolved)

        # Verify all images exist
        all_exist = all(p.exists() for p in resolved_paths)
        if not all_exist:
            print(f"Row {idx} ({user_id}): Image(s) missing, skipping")
            continue

        print(f"\n[{idx+1}/{total_rows}] Processing {user_id}...", end=" ", flush=True)

        try:
            # Analyze claim
            result = analyze_claim(
                image_paths=resolved_paths,
                user_claim=row.get("user_claim", ""),
                claim_object=row.get("claim_object", "unknown")
            )

            # Normalize prediction
            norm = normalize_prediction(
                result,
                user_claim=row.get("user_claim", ""),
                claim_object=row.get("claim_object", "unknown")
            )

            # Extract expected values from CSV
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

            print("✓")

        except Exception as e:
            print(f"ERROR: {e}")
            continue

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

    print("\n" + "="*70)
    print("EVALUATION RESULTS: RAW vs NORMALIZED")
    print("="*70)
    print(f"Total Rows Evaluated: {total_rows}\n")

    # Raw results
    print("RAW PREDICTIONS (from Gemini):")
    print(f"  Exact Matches (all 4 fields): {raw_exact}/{total_rows} ({raw_exact_pct}%)")
    print(f"  Field Accuracy:")
    for field in compare_fields:
        acc = raw_accuracy.get(field, 0)
        print(f"    {field:25s}: {raw_matches[field]:3d}/{total_rows} ({acc:6.2f}%)")

    # Normalized results
    print(f"\nNORMALIZED PREDICTIONS (after rules applied):")
    print(f"  Exact Matches (all 4 fields): {normalized_exact}/{total_rows} ({normalized_exact_pct}%)")
    print(f"  Field Accuracy:")
    for field in compare_fields:
        acc = normalized_accuracy.get(field, 0)
        print(f"    {field:25s}: {normalized_matches[field]:3d}/{total_rows} ({acc:6.2f}%)")

    # Improvement
    print(f"\nIMPROVEMENT:")
    print(f"  Exact Match Improvement: {results['summary']['improvement']['exact_match_delta']} ({results['summary']['improvement']['exact_match_pct_delta']:+.2f}%)")
    for field in compare_fields:
        raw_acc = raw_accuracy.get(field, 0)
        norm_acc = normalized_accuracy.get(field, 0)
        delta = norm_acc - raw_acc
        print(f"  {field:25s}: {delta:+.2f}% (raw {raw_acc:6.2f}% → normalized {norm_acc:6.2f}%)")

    print(f"\nResults saved to: {output_path}")

    return results


if __name__ == "__main__":
    evaluate_sample_claims()
