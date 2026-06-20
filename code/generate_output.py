"""
Generate output.csv by processing all claims.csv rows.
Applies normalization to predictions before writing.
Supports resumable runs: skips rows already in output.csv.
Writes output after every row for checkpoint recovery.
"""
import os
import json
import sys
import csv
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from main import analyze_claim
from normalizer import normalize_prediction

load_dotenv()


def load_processed_rows(output_csv: Path) -> set:
    """Load set of (user_id, image_paths) tuples already processed in output.csv."""
    if not output_csv.exists():
        return set()
    try:
        df = pd.read_csv(output_csv)
        # Return set of (user_id, image_paths) tuples as unique key per claim
        return set(zip(df['user_id'], df['image_paths'])) if len(df) > 0 else set()
    except Exception as e:
        print(f"Warning: Could not read {output_csv}: {e}")
        return set()


def get_output_columns() -> list:
    """Return column order for output.csv."""
    return [
        "user_id",
        "image_paths",
        "user_claim",
        "claim_object",
        "evidence_standard_met",
        "evidence_standard_met_reason",
        "risk_flags",
        "issue_type",
        "object_part",
        "claim_status",
        "claim_status_justification",
        "supporting_image_ids",
        "valid_image",
        "severity",
    ]


def get_default_prediction() -> dict:
    """Return default prediction when analysis fails."""
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "Unable to process claim",
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Processing error; manual review required",
        "supporting_image_ids": "none",
        "valid_image": False,
        "severity": "unknown",
        "raw_gemini_text": "",
    }


def generate_output():
    """Process all claims and generate output.csv with normalization."""
    repo_root = Path(__file__).resolve().parent.parent
    ds = repo_root / "dataset"
    claims_csv = ds / "claims.csv"
    output_csv = ds / "output.csv"

    if not claims_csv.exists():
        print(f"ERROR: {claims_csv} not found")
        return False

    # Load claims
    df = pd.read_csv(claims_csv)
    total_rows = len(df)
    print(f"Loaded {total_rows} claims from {claims_csv}")

    # Check which rows already processed
    processed = load_processed_rows(output_csv)
    remaining = total_rows - len(processed)
    print(f"Already processed: {len(processed)} rows")
    print(f"Remaining: {remaining} rows\n")

    # Initialize output columns if file doesn't exist
    columns = get_output_columns()
    if not output_csv.exists():
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
        print(f"Created new output file: {output_csv}\n")

    # Process each row
    processed_count = 0
    skipped_count = 0
    error_count = 0

    for idx, row in df.iterrows():
        user_id = row.get("user_id")
        image_paths_str = str(row.get("image_paths", ""))

        # Skip if already processed (check by user_id + image_paths tuple)
        row_key = (user_id, image_paths_str)
        if row_key in processed:
            skipped_count += 1
            continue

        processed_count += 1
        total_processed = processed_count + len(processed)
        print(f"[{total_processed:2d}/{ total_rows}] {user_id:15s}", end=" ", flush=True)

        try:
            # Resolve image paths
            image_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]

            resolved_paths = []
            for csv_path in image_paths:
                candidate1 = repo_root / csv_path
                candidate2 = ds / csv_path
                if candidate1.exists():
                    resolved = candidate1
                elif candidate2.exists():
                    resolved = candidate2
                else:
                    # Image not found, but continue anyway
                    resolved = candidate1  # Will fail in analyze_claim
                resolved_paths.append(resolved)

            # Check if all images exist
            images_exist = all(p.exists() for p in resolved_paths)
            if not images_exist:
                print("SKIP (images missing)")
                # Write default output for missing images
                default = get_default_prediction()
                output_row = {
                    "user_id": user_id,
                    "image_paths": image_paths_str,
                    "user_claim": row.get("user_claim", ""),
                    "claim_object": row.get("claim_object", "unknown"),
                    "evidence_standard_met": default["evidence_standard_met"],
                    "evidence_standard_met_reason": "Images not found in dataset",
                    "risk_flags": "damage_not_visible",
                    "issue_type": default["issue_type"],
                    "object_part": default["object_part"],
                    "claim_status": default["claim_status"],
                    "claim_status_justification": default["claim_status_justification"],
                    "supporting_image_ids": default["supporting_image_ids"],
                    "valid_image": default["valid_image"],
                    "severity": default["severity"],
                }
                _append_to_csv(output_csv, output_row, columns)
                error_count += 1
                continue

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

            # Use normalized values
            output_row = {
                "user_id": user_id,
                "image_paths": image_paths_str,
                "user_claim": row.get("user_claim", ""),
                "claim_object": row.get("claim_object", "unknown"),
                "evidence_standard_met": result.get("evidence_standard_met", False),
                "evidence_standard_met_reason": result.get("evidence_standard_met_reason", ""),
                "risk_flags": result.get("risk_flags", "none"),
                "issue_type": norm['normalized'].get("issue_type", "unknown"),
                "object_part": norm['normalized'].get("object_part", "unknown"),
                "claim_status": norm['normalized'].get("claim_status", "not_enough_information"),
                "claim_status_justification": result.get("claim_status_justification", ""),
                "supporting_image_ids": result.get("supporting_image_ids", "none"),
                "valid_image": result.get("valid_image", False),
                "severity": norm['normalized'].get("severity", "unknown"),
            }

            # Append to CSV (checkpoint after every row)
            _append_to_csv(output_csv, output_row, columns)
            print("OK")

        except Exception as e:
            print(f"ERROR: {str(e)[:60]}")
            # Write default output on error
            default = get_default_prediction()
            try:
                output_row = {
                    "user_id": user_id,
                    "image_paths": row.get("image_paths", ""),
                    "user_claim": row.get("user_claim", ""),
                    "claim_object": row.get("claim_object", "unknown"),
                    "evidence_standard_met": default["evidence_standard_met"],
                    "evidence_standard_met_reason": f"Error: {str(e)[:100]}",
                    "risk_flags": "manual_review_required",
                    "issue_type": default["issue_type"],
                    "object_part": default["object_part"],
                    "claim_status": default["claim_status"],
                    "claim_status_justification": default["claim_status_justification"],
                    "supporting_image_ids": default["supporting_image_ids"],
                    "valid_image": default["valid_image"],
                    "severity": default["severity"],
                }
                _append_to_csv(output_csv, output_row, columns)
            except Exception as e2:
                print(f"  Failed to write default: {e2}")

            error_count += 1
            continue

    # Print summary
    print("\n" + "="*70)
    print("OUTPUT GENERATION COMPLETE")
    print("="*70)
    print(f"Total Claims: {total_rows}")
    print(f"New Processed: {processed_count}")
    print(f"Already Processed: {len(processed)}")
    print(f"Total in Output: {len(processed) + processed_count}")
    print(f"Errors/Skipped: {error_count}")
    print(f"\nOutput saved to: {output_csv}")

    # Verify output
    if output_csv.exists():
        output_df = pd.read_csv(output_csv)
        print(f"Output rows: {len(output_df)}")

    return True


def _append_to_csv(csv_path: Path, row: dict, columns: list) -> None:
    """Append a single row to CSV file."""
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writerow(row)


if __name__ == "__main__":
    success = generate_output()
    sys.exit(0 if success else 1)
