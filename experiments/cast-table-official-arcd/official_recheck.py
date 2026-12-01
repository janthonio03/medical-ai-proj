"""Recompute official ARCD Full/Sampled scores from raw shard outputs and compare with verified.json.

Usage: python3 -I official_recheck.py <extracted results root> <r1 package root (for audit.py)>
"""
import json
from pathlib import Path
import sys


def main(results, package):
    sys.path.insert(0, str(package))
    from audit import aggregate, answer, scores

    runs = Path(results) / 'work/runs/full'
    plan = json.loads((runs / 'plan.json').read_text())
    verified = json.loads((runs / 'verified.json').read_text())
    predictions, rows = {}, {'full': [], 'sampled': []}
    for index, shard in enumerate(plan['shards']):
        out = json.loads((runs / 'shards' / str(index) / 'result.json').read_text())['sample info']
        assert len(out) == len(shard['rows']), index
        for item, row in zip(shard['rows'], out):
            assert row['question'] == item['data']['question'], item['id']
            predictions[item['id']] = row['prediction']
            rows[shard['cohort']].append((item['id'], item['kind'], item['answer'], row['prediction']))
    full_items = {i: (k, a) for i, k, a, _ in rows['full']}
    sampled_ids = {r['id'] for r in verified['comparisons']['sampled']}
    for compared in verified['comparisons']['sampled']:
        source = compared.get('official_reused_from_full')
        if source is not None:
            rows['sampled'].append((compared['id'], compared['kind'], compared['reference'], predictions[source]))
    assert len(rows['full']) == 1061 and len(rows['sampled']) == 254
    assert {r[0] for r in rows['sampled']} == sampled_ids
    result = {}
    for cohort, items in rows.items():
        cast = aggregate([(k, scores(p, a, k)[0]) for _, k, a, p in items])
        public = aggregate([(k, scores(p, a, k)[1]) for _, k, a, p in items])
        stored = verified['tested'][cohort]
        for name, value in (('CAST', cast), ('ARCD_public', public)):
            for key in ('n', 'closed', 'open', 'overall'):
                assert abs(value[key] - stored[name][key]) < 1e-9, (cohort, name, key)
        result[cohort] = dict(CAST=cast, ARCD_public=public)
        print(cohort, 'CAST', *(f"{cast[k]:.2f}" for k in ('closed', 'open', 'overall')),
              '| public', *(f"{public[k]:.2f}" for k in ('closed', 'open', 'overall')),
              f"| n={cast['n']} ({cast['n_closed']}/{cast['n_open']})")
    print('OFFICIAL_RECHECK_PASS raw outputs reproduce verified.json')
    return result, verified


def summarize(results, package, out, archive_sha256):
    """Write the public aggregate evidence (no per-question outputs)."""
    result, verified = main(results, package)
    states = {}
    for job, report in verified['accounting'].items():
        assert report['available'], job
        for row in report['rows']:
            task, state, code = row.split('|')[:3]
            if '.' not in task:
                assert (state, code) == ('COMPLETED', '0:0'), row
                states[task] = state
    smoke = json.loads((Path(results) / 'work/runs/smoke/verified.json').read_text())
    pick = lambda m: {k: m[k] for k in ('n', 'n_closed', 'n_open', 'closed', 'open', 'overall', 'macro')}
    cohorts = {}
    for cohort in ('full', 'sampled'):
        t = verified['tested'][cohort]
        cohorts[cohort] = dict(
            CAST_scoring=pick(result[cohort]['CAST']), ARCD_public_string_scoring=pick(result[cohort]['ARCD_public']),
            official_native_accuracy=t['native_official_accuracy'],
            paired_with_archived_job_507884=dict(
                n=t['all_paired_n'], identical_predictions=t['all_paired_prediction_matches'],
                equal_conditioning_n=t['equal_conditioning_n'],
                equal_conditioning_identical_predictions=t['comparison_prediction_match'],
                CAST_delta_all_paired=pick(t['all_paired_CAST_delta'])))
    body = dict(
        date_kst='2026-12-02', scope='Official ARCD CLI (unchanged) on Phi-3.5V-Med; SLAKE English test 1,061 and released 254-question sample',
        official_commit=verified['source']['commit'], smoke_job=list(smoke['accounting']),
        dedup_witness_passed=smoke['dedup_witness']['passed'], full_jobs=list(verified['accounting']),
        array_tasks_completed_0_0=len(states), accounting_unconfirmed_shards=verified['accounting_unconfirmed_shards'],
        sampled_reused_from_full=verified['sampled_reused_from_full'], results_archive_sha256=archive_sha256,
        scoring=dict(CAST='CLOSED substring; OPEN reference-token-set recall',
                     ARCD_public='case-insensitive whole-answer substring',
                     official_native='official evaluator acc field with the reference stored in the official input JSON'),
        cohorts=cohorts)
    Path(out).write_text(json.dumps(body, indent=2) + '\n')
    print('SUMMARY_WRITTEN', out, len(states), 'array tasks')


if __name__ == '__main__':
    if len(sys.argv) == 5:
        summarize(*sys.argv[1:5])
    else:
        main(*sys.argv[1:3])
