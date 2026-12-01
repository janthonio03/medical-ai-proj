"""Read the original failed Job 509687 receipts and check unaffected smoke criteria."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from audit import read, require


def summarize(case_list):
    counters = Counter()
    for case in case_list:
        n = len(case['ids'])
        calls = case['calls']
        for k, passed in {
            'token_range': 1 <= n <= 256,
            'branch_equal': case['branch_equal'],
            'cfg': calls.get('cfg') == n and case.get('cfg_scale') == 1.5,
            'embedding_callbacks_match_tokens': calls.get('_embedding_hook') == n,
            'attention_hook_absent': not calls.get('_attention_hook'),
            'fa2_kernel': bool(calls.get('flash_attn_func') or calls.get('flash_attn_varlen_func')),
        }.items():
            counters[k] += passed
    return dict(cases=len(case_list), counts=dict(counters),
                old_guard_failed=sum(case['calls'].get('_embedding_hook') != 1 for case in case_list),
                observed_attenuation=sum(case.get('embedding_max_delta',0) > 0 for case in case_list),
                samples=[dict(tokens=len(case['ids']), embedding=case['calls'].get('_embedding_hook'),
                              cfg=case['calls'].get('cfg')) for case in case_list])


def inspect(root, job):
    import ariel
    run = root/'work/runs/smoke'
    plan = read(run/'plan.json')
    receipts = [read(p) for p in (run/'submissions').glob('*.json')]
    [submission] = [r for r in receipts if r['job_id']==job]
    okay = []
    for i in submission['requested']:
        observed = dict(shard=i)
        try:
            shard = plan['shards'][i]
            d = run/'shards'/str(i)/('attempt-'+submission['ticket'])
            traced = read(d/'diagnostic.json')
            output = ariel.check_outputs(d/'result.json',shard)
            rows = traced['cases']
            findings = summarize(rows)
            runtime = traced['runtime']
            observed.update(findings, cohort=shard['cohort'], artifact_rows=len(output),
                            backend=runtime.get('backend'), dtype=runtime.get('dtype'))
            same_cases = len(rows)==len(output) and all(
                r['question']==out['question'] and len(r['ids'])==len(out['token_preds'])
                for r,out in zip(rows,output))
            passed = (same_cases and findings['observed_attenuation']>0 and findings['old_guard_failed']>0
                      and len(findings['counts'])==6 and all(v==len(rows) for v in findings['counts'].values()))
            observed['old_hook_counter_explains_failure'] = passed
            okay.append(passed)
        except (OSError, ValueError, KeyError, TypeError) as e:
            observed['error'] = str(e)
            okay.append(False)
        print(json.dumps(observed,ensure_ascii=False),flush=True)
    require(len(okay)==2 and all(okay), 'Additional failure in old receipts; review the shards above before retry')
    print('PRIOR_SMOKE_COUNTER_DIAGNOSIS_PASS',job)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('old_root',type=Path)
    p.add_argument('job')
    a = p.parse_args()
    inspect(a.old_root,a.job)
