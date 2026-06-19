"""
Run the current analyzer on all rows in dataset/sample_claims.csv and compare to labels.
Print accuracies for claim_status, issue_type, object_part, severity and show 5 mismatches.
"""
from pathlib import Path
import pandas as pd
import json
import importlib.util
import multiprocessing
import traceback
spec = importlib.util.spec_from_file_location('main_module', str(Path(__file__).resolve().parents[1] / 'code' / 'main.py'))
main_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main_module)
analyze_image = main_module.analyze_image
load_first_sample_image = main_module.load_first_sample_image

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

def _worker_analyze(path, q):
    try:
        # analyze_image may accept Path or str depending on implementation
        res = analyze_image(path)
        q.put(("ok", res))
    except Exception:
        q.put(("error", traceback.format_exc()))


def run_analyze_with_timeout(path, timeout=60):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_worker_analyze, args=(str(path), q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"issue_type":"unknown","object_part":"unknown","severity":"unknown","raw_text":"","evidence_standard_met":False, "error":"timeout"}
    if q.empty():
        return {"issue_type":"unknown","object_part":"unknown","severity":"unknown","raw_text":"","evidence_standard_met":False, "error":"no_result"}
    status, payload = q.get()
    if status == "ok":
        return payload
    else:
        return {"issue_type":"unknown","object_part":"unknown","severity":"unknown","raw_text":"","evidence_standard_met":False, "error": payload}

for idx, row in claims.iterrows():
    user_id = row['user_id']
    csv_path = row['image_paths'].split(';')[0].strip()
    resolved = resolve_path(repo_root, csv_path)
    print(f"Processing {idx+1}/{len(claims)}: {user_id} -> {csv_path} -> {resolved} (exists={resolved.exists()})")
    # If present in cache, skip re-analysis
    cache_key = str(resolved).replace('\\','/')
    if cache_key in cache:
        pred = cache[cache_key]
        print(f"Using cached result for {csv_path}")
    else:
        if not resolved.exists():
            pred = {"issue_type":"unknown","object_part":"unknown","severity":"unknown","raw_text":"","evidence_standard_met":False}
        else:
            pred = run_analyze_with_timeout(resolved, timeout=60)
        # If successful (not timeout and no error key), cache it
        if isinstance(pred, dict) and not pred.get('error'):
            cache[cache_key] = pred
            try:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(cache, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
    # derive claim_status prediction: simple heuristic
    issue = pred.get('issue_type','unknown')
    if issue == 'unknown':
        pred_status = 'not_enough_information'
    elif issue == 'none':
        pred_status = 'contradicted'
    else:
        pred_status = 'supported'

    results.append({
        'index': idx,
        'user_id': user_id,
        'csv_path': csv_path,
        'label_claim_status': row['claim_status'],
        'label_issue_type': row['issue_type'],
        'label_object_part': row['object_part'],
        'label_severity': row['severity'],
        'pred_claim_status': pred_status,
        'pred_issue_type': pred.get('issue_type','unknown'),
        'pred_object_part': pred.get('object_part','unknown'),
        'pred_severity': pred.get('severity','unknown'),
        'raw_text': pred.get('raw_text','')[:1000],
    })

# compute accuracies
total = len(results)
acc_claim = sum(1 for r in results if r['label_claim_status']==r['pred_claim_status'])/total
acc_issue = sum(1 for r in results if r['label_issue_type']==r['pred_issue_type'])/total
acc_part = sum(1 for r in results if r['label_object_part']==r['pred_object_part'])/total
acc_sev = sum(1 for r in results if r['label_severity']==r['pred_severity'])/total

print('\nTotals:', total)
print('Accuracy claim_status:', acc_claim)
print('Accuracy issue_type:', acc_issue)
print('Accuracy object_part:', acc_part)
print('Accuracy severity:', acc_sev)

# show up to 5 mismatches (by claim_status then issue)
mismatches = [r for r in results if not (r['label_claim_status']==r['pred_claim_status'] and r['label_issue_type']==r['pred_issue_type'] and r['label_object_part']==r['pred_object_part'] and r['label_severity']==r['pred_severity'])]
print('\nMismatches count:', len(mismatches))
for m in mismatches[:5]:
    print('\n--- Mismatch ---')
    print('index', m['index'], 'user', m['user_id'])
    print('csv', m['csv_path'])
    print('labels: status=%s issue=%s part=%s severity=%s' % (m['label_claim_status'], m['label_issue_type'], m['label_object_part'], m['label_severity']))
    print('preds:  status=%s issue=%s part=%s severity=%s' % (m['pred_claim_status'], m['pred_issue_type'], m['pred_object_part'], m['pred_severity']))
    print('raw_text preview:\n', m['raw_text'])

# save results to temp file for review
with open(repo_root / 'sample_eval_results.json','w',encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print('\nSaved detailed results to sample_eval_results.json')
