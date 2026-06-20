# generate_output.py

Generate predictions for all 45 claims in `dataset/claims.csv` and write to `dataset/output.csv`.

## Features

✅ **Resumable**: Skips rows already processed (checks `output.csv`)
✅ **Checkpoint Recovery**: Saves after every row
✅ **Normalized Output**: Applies mapping rules before writing
✅ **Error Handling**: Writes defaults on API errors, continues processing
✅ **Progress Reporting**: Shows [current/total] with user_id

## Usage

```bash
python code/generate_output.py
```

### Example Output

```
Loaded 44 claims from dataset/claims.csv
Already processed: 0 users
Remaining: 44 users

[  1/44] user_002        OK
[  2/44] user_003        OK
[  3/44] user_004        SKIP (images missing)
...
[44/44] user_050        OK

======================================================================
OUTPUT GENERATION COMPLETE
======================================================================
Total Claims: 44
New Processed: 44
Already Processed: 0
Total in Output: 44
Errors/Skipped: 0

Output saved to: dataset/output.csv
Output rows: 44
```

## Process Flow

1. **Load claims.csv** - Read all input rows
2. **Check output.csv** - Identify already-processed users
3. **For each unprocessed row**:
   - Resolve image paths (check repo_root and dataset/)
   - Call `analyze_claim()` from main.py
   - Apply `normalize_prediction()` from normalizer.py
   - Use **normalized values** for output
   - Append to output.csv (checkpoint)
   - On error: write default values, continue
4. **Print summary** - Show progress and statistics

## Output Columns (in order)

```
user_id, image_paths, user_claim, claim_object,
evidence_standard_met, evidence_standard_met_reason,
risk_flags, issue_type, object_part, claim_status,
claim_status_justification, supporting_image_ids, valid_image, severity
```

## Normalization Rules Applied

From `code/normalizer.py`:

| Field | Rule |
|-------|------|
| **issue_type** | `glass_shatter` → `crack` |
| **object_part** | Strip suffixes (`_panel`, `_area`); context-aware mapping |
| **severity** | Apply discount: single dents/scratches → lower severity |

Raw Gemini output is **NOT** stored in output.csv (to keep file clean).

## Resumable Runs

If interrupted:
- Already-processed rows (in output.csv) are skipped
- Unprocessed rows continue from where it left off
- No duplicate entries

```bash
# Run 1: Processes rows 1-20, hits API quota
python code/generate_output.py

# Run 2 (tomorrow): Skips rows 1-20, processes rows 21-44
python code/generate_output.py
```

## Error Handling

When `analyze_claim()` fails (API error, timeout, missing images):

| Field | Default Value |
|-------|---|
| evidence_standard_met | false |
| evidence_standard_met_reason | "Unable to process claim" or specific error |
| risk_flags | "manual_review_required" |
| issue_type | "unknown" |
| object_part | "unknown" |
| claim_status | "not_enough_information" |
| severity | "unknown" |

Script continues processing remaining rows.

## API Quota Notes

- Free tier Gemini API: 20 requests/day
- 44 claims require 44 API calls
- Running full dataset requires:
  - **Option 1**: Paid Gemini tier (higher quota)
  - **Option 2**: Multiple days with resumable runs
  - **Option 3**: Cache first 20 rows, run 24 hours later for rows 21-44

## Troubleshooting

**"Images missing"**
- Script checks repo_root and dataset/ for image paths
- If not found, writes SKIP status

**"Unable to parse response"**
- Gemini returned malformed JSON
- Script writes default values with error note

**"Retries exhausted"**
- Gemini API quota hit
- Script saves current progress and exits
- Run again tomorrow to resume

## Related Files

- `code/main.py` - `analyze_claim()` function
- `code/normalizer.py` - `normalize_prediction()` function
- `dataset/claims.csv` - Input data (44 rows)
- `dataset/output.csv` - Output file (created/updated)
- `code/evaluation/evaluate_cached.py` - Evaluate using cached results
