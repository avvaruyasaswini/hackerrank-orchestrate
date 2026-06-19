"""
Run sample rows 0-4 using existing analyze_image from code/main.py, using cache and timeout.
Print required fields per row and update cache.
"""
from pathlib import Path
import importlib.util
import pandas as pd
import json
import multiprocessing
import traceback

# load main module
spec = importlib.util.spec_from_file_location('main_module', str(Path(__file__).resolve().parents[1] / 'code' / 'main.py'))
main_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main_module)
analyze_image = main_module.analyze_image

repo_root = Path(__file__).resolve().parents[1]
ds = repo_root / 'dataset'
claims = pd.read_csv(ds / 'sample_claims.csv')

# cache
cache_path = repo_root / 'sample_eval_cache.json'
if cache_path.exists():
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
    except Exception:
        cache = {}
else:
    cache = {}

# timeout wrapper
import time

def _worker_analyze(path, q):
    try:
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

# process rows 0-4
for idx in range(0,5):
    row = claims.iloc[idx]
    user = row['user_id']
    csv_path = str(row['image_paths']).split(';')[0].strip()
    candidate1 = repo_root / csv_path
    candidate2 = ds / csv_path
    resolved = candidate1 if candidate1.exists() else candidate2
    cache_key = str(resolved).replace('\\','/')

    if cache_key in cache:
        pred = cache[cache_key]
        used_cache = True
    else:
        if not resolved.exists():
            pred = {"issue_type":"unknown","object_part":"unknown","severity":"unknown","raw_text":"","evidence_standard_met":False}
        else:
            pred = run_analyze_with_timeout(resolved, timeout=60)
        # cache successful
        if isinstance(pred, dict) and not pred.get('error'):
            cache[cache_key] = pred
            try:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(cache, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
        used_cache = False

    # derive predicted claim_status
    issue = pred.get('issue_type','unknown')
    if issue == 'unknown':
        pred_status = 'not_enough_information'
    elif issue == 'none':
        pred_status = 'contradicted'
    else:
        pred_status = 'supported'

    print('--- Row', idx, '---')
    print('user_claim:', user)
    print('expected issue_type:', row['issue_type'])
    print('predicted issue_type:', pred.get('issue_type','unknown'))
    print('expected object_part:', row['object_part'])
    print('predicted object_part:', pred.get('object_part','unknown'))
    print('expected claim_status:', row['claim_status'])
    print('predicted claim_status:', pred_status)
    print('used_cache:', used_cache)
    print()

print('Done.')
