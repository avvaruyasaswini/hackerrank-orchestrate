"""
Analyze error rows in output.csv without modifying any files.
Counts rows with 429 or parse errors and lists details.
"""
import csv
from pathlib import Path

def analyze_errors():
    """Analyze error rows in output.csv."""
    repo_root = Path(__file__).resolve().parent.parent
    output_csv = repo_root / "dataset" / "output.csv"

    if not output_csv.exists():
        print(f"ERROR: {output_csv} not found")
        return

    bad_rows = []

    try:
        with open(output_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row_num, row in enumerate(reader, start=2):  # Start at 2 (header is row 1)
                justification = row.get('claim_status_justification', '')
                reason = row.get('evidence_standard_met_reason', '')
                user_id = row.get('user_id', 'unknown')

                has_429 = '429 RESOURCE_EXHAUSTED' in justification if justification else False
                has_parse_error = 'Unable to parse response' in reason if reason else False

                if has_429 or has_parse_error:
                    error_types = []
                    if has_429:
                        error_types.append('429')
                    if has_parse_error:
                        error_types.append('parse_error')

                    bad_rows.append({
                        'row_num': row_num,
                        'user_id': user_id,
                        'errors': ', '.join(error_types)
                    })

    except Exception as e:
        print(f"ERROR reading file: {e}")
        return

    # Print results
    print(f"\n{'='*70}")
    print(f"ERROR ANALYSIS: {output_csv}")
    print(f"{'='*70}\n")

    print(f"Total error rows: {len(bad_rows)}\n")

    if len(bad_rows) == 0:
        print("No error rows found!")
        return

    # Extract unique user_ids
    unique_users = sorted(set(row['user_id'] for row in bad_rows))
    print(f"Unique users with errors ({len(unique_users)}):")
    for user in unique_users:
        count = sum(1 for row in bad_rows if row['user_id'] == user)
        print(f"  {user:15s} ({count} rows)")

    print(f"\n{'Row #':>8s} | {'User ID':15s} | {'Error Type':<20s}")
    print(f"{'-'*8}-+-{'-'*15}-+-{'-'*20}")
    for row in bad_rows:
        print(f"{row['row_num']:>8d} | {row['user_id']:15s} | {row['errors']:<20s}")

    print(f"\n{'='*70}")

if __name__ == "__main__":
    analyze_errors()
