import json
from pathlib import Path
p = Path(__file__).resolve().parents[1] / 'sample_eval_results.json'
with open(p,'r',encoding='utf-8') as f:
    results=json.load(f)

total=len(results)
acc_claim=sum(1 for r in results if r['label_claim_status']==r['pred_claim_status'])/total
acc_issue=sum(1 for r in results if r['label_issue_type']==r['pred_issue_type'])/total
acc_part=sum(1 for r in results if r['label_object_part']==r['pred_object_part'])/total
acc_sev=sum(1 for r in results if r['label_severity']==r['pred_severity'])/total

print('Totals:', total)
print('Accuracy claim_status:', acc_claim)
print('Accuracy issue_type:', acc_issue)
print('Accuracy object_part:', acc_part)
print('Accuracy severity:', acc_sev)

mismatches=[r for r in results if not (r['label_claim_status']==r['pred_claim_status'] and r['label_issue_type']==r['pred_issue_type'] and r['label_object_part']==r['pred_object_part'] and r['label_severity']==r['pred_severity'])]
print('\nMismatches count:', len(mismatches))
for m in mismatches[:5]:
    print('\n--- Mismatch ---')
    print('index', m['index'], 'user', m['user_id'])
    print('csv', m['csv_path'])
    print('labels: status=%s issue=%s part=%s severity=%s' % (m['label_claim_status'], m['label_issue_type'], m['label_object_part'], m['label_severity']))
    print('preds:  status=%s issue=%s part=%s severity=%s' % (m['pred_claim_status'], m['pred_issue_type'], m['pred_object_part'], m['pred_severity']))
    print('raw_text preview:\n', m['raw_text'])
