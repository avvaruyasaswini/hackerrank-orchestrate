"""
Run the current analyzer on all rows in dataset/sample_claims.csv and compare to labels.
Print accuracies for claim_status, issue_type, object_part, severity and show 10 mismatches.
"""
from pathlib import Path
import pandas as pd
import json
import importlib.util
import os
import sys

spec = importlib.util.spec_from_file_location('main_module', str(Path(__file__).resolve().parents[1] / 'code' / 'main.py'))
main_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main_module)
analyze_claim = main_module.analyze_claim

repo_root = Path(__file__).resolve().parents[1]
ds = repo_root / 'dataset'

# load sample claims
claims = pd.read_csv(ds / 'sample_claims.csv')

results = []

# Simple cache to store successful predictions and skip on reruns
cache_path = repo_root / 'sample_eval_cache.json'
if cache_path.exists():
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
    except Exception:
        cache = {}
else:
    cache = {}

# helper: resolve csv path same as main logic
def resolve_path(repo_root: Path, csv_path: str) -> Path:
    ds = repo_root / 'dataset'
    candidate1 = repo_root / csv_path
    candidate2 = ds / csv_path
    if candidate1.exists():
        return candidate1
    return candidate2

for idx, row in claims.iterrows():
    user_id = row['user_id']
    claim_object = row.get('claim_object', 'unknown')
    user_claim = row.get('user_claim', '')
    image_paths_str = str(row.get('image_paths', ''))
    image_paths = [p.strip() for p in image_paths_str.split(';') if p.strip()]
    
    # Resolve all image paths
    resolved_paths = []
    for csv_path in image_paths:
        resolved = resolve_path(repo_root, csv_path)
        resolved_paths.append(resolved)
    
    sys.stdout.write(f"[{idx+1}/{len(claims)}] {user_id} ({len(resolved_paths)} images)")
    sys.stdout.flush()
    
    # If present in cache, skip re-analysis
    cache_key = f"{user_id}_{image_paths_str}".replace('\\','/')
    if cache_key in cache:
        pred = cache[cache_key]
        sys.stdout.write(" [cached]")
        sys.stdout.flush()
    else:
        # Check if all images exist
        all_exist = all(p.exists() for p in resolved_paths)
        if not all_exist:
            missing = [str(p) for p in resolved_paths if not p.exists()]
            sys.stdout.write(f" [missing: {missing}]")
            sys.stdout.flush()
            pred = {"claim_status": "not_enough_information", "issue_type": "unknown", "object_part": "unknown", "severity": "unknown", "raw_gemini_text": "", "evidence_standard_met": False}
        else:
            sys.stdout.write(" [analyzing]")
            sys.stdout.flush()
            try:
                pred = analyze_claim(image_paths=resolved_paths, user_claim=user_claim, claim_object=claim_object)
            except Exception as e:
                sys.stdout.write(f" [error: {str(e)[:50]}]")
                sys.stdout.flush()
                pred = {"claim_status": "not_enough_information", "issue_type": "unknown", "object_part": "unknown", "severity": "unknown", "raw_gemini_text": "", "evidence_standard_met": False, "error": str(e)[:100]}
        
        # If successful (not error), cache it
        if isinstance(pred, dict) and not pred.get('error'):
            cache[cache_key] = pred
            try:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(cache, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
    
    sys.stdout.write("\n")
    sys.stdout.flush()
    
    results.append({
        'index': idx,
        'user_id': user_id,
        'image_paths': image_paths_str,
        'label_claim_status': row.get('claim_status', 'unknown'),
        'label_issue_type': row.get('issue_type', 'unknown'),
        'label_object_part': row.get('object_part', 'unknown'),
        'label_severity': row.get('severity', 'unknown'),
        'pred_claim_status': pred.get('claim_status', 'unknown'),
        'pred_issue_type': pred.get('issue_type', 'unknown'),
        'pred_object_part': pred.get('object_part', 'unknown'),
        'pred_severity': pred.get('severity', 'unknown'),
        'raw_text': pred.get('raw_gemini_text', '')[:500],
    })

# compute accuracies
total = len(results)
acc_claim = sum(1 for r in results if r['label_claim_status']==r['pred_claim_status'])/total if total > 0 else 0
acc_issue = sum(1 for r in results if r['label_issue_type']==r['pred_issue_type'])/total if total > 0 else 0
acc_part = sum(1 for r in results if r['label_object_part']==r['pred_object_part'])/total if total > 0 else 0
acc_sev = sum(1 for r in results if r['label_severity']==r['pred_severity'])/total if total > 0 else 0

sys.stdout.write(f"\nTotal rows: {total}\n")
sys.stdout.write(f"Accuracy claim_status: {acc_claim:.1%}\n")
sys.stdout.write(f"Accuracy issue_type: {acc_issue:.1%}\n")
sys.stdout.write(f"Accuracy object_part: {acc_part:.1%}\n")
sys.stdout.write(f"Accuracy severity: {acc_sev:.1%}\n")

# show up to 10 mismatches
mismatches = [r for r in results if not (r['label_claim_status']==r['pred_claim_status'] and r['label_issue_type']==r['pred_issue_type'] and r['label_object_part']==r['pred_object_part'] and r['label_severity']==r['pred_severity'])]
sys.stdout.write(f"\nMismatches count: {len(mismatches)}\n")
for i, m in enumerate(mismatches[:10], 1):
    sys.stdout.write(f"\n[{i}] {m['user_id']}\n")
    sys.stdout.write(f"  Labels:  status={m['label_claim_status']} issue={m['label_issue_type']} part={m['label_object_part']} severity={m['label_severity']}\n")
    sys.stdout.write(f"  Preds:   status={m['pred_claim_status']} issue={m['pred_issue_type']} part={m['pred_object_part']} severity={m['pred_severity']}\n")

# save results to file
output_file = repo_root / 'evaluation' / 'sample_eval_results.json'
output_file.parent.mkdir(parents=True, exist_ok=True)
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump({
        'summary': {
            'total': total,
            'accuracy_claim_status': round(float(acc_claim)*100, 2),
            'accuracy_issue_type': round(float(acc_issue)*100, 2),
            'accuracy_object_part': round(float(acc_part)*100, 2),
            'accuracy_severity': round(float(acc_sev)*100, 2),
            'mismatches_total': len(mismatches),
        },
        'results': results,
        'mismatches': mismatches[:10],
    }, f, indent=2, ensure_ascii=False)

sys.stdout.write(f"\nResults saved to {output_file}\n")
