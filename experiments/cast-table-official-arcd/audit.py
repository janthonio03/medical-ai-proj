"""Audit the released SLAKE sample and rescore archived predictions with fixed inputs."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import tarfile
import unicodedata
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'eval.zip': '32603b864b123bdc2cb0b4933e1d3efae1f02ac743e31abb6866cfc689a1baa6',
    'slake-region.zip': '4f0aeba4bcb968ceb015205e144c4a3cac1dbf9893883a4ac661138a584929fb',
    'slake-train.json': '7a9fb81f9d7bb145c3d7e9bc8d3b9016ba18b6539ea5031a53bae8fd3cd991c3',
    'slake-validation.json': '32b016440b0c3be11056a78a18eeab46333268407fbb6e6b32f9f4c2debc50f6',
    'slake-test.json': '6be8f7b4c5a46cdbc713a5210a25b6ed5aa1fd1574c83cefb4f998131f17c2c3',
}
JOBS = {
    '506729': ('a6e62f759681f77a6426bc64445c031a9e6120e2545aed49a12e7cc5f57e5181', ('VCD', 'DoLA', 'CAST')),
    '506838': ('b899babf289f603abcfcbe32f6834fdb64c276a5100dda900b6bc3ddfbd0fe04', ('OPERA',)),
    '507884': ('126603bee1be5179c368b2a19bf9f6d5d2c3fc949f7188e2fe8901c823af120e', ('ARCD',)),
}
METRICS = ('closed', 'open', 'overall')
ARCD_PAPER = dict(Vanilla=(61.42, 38.58, 50.00), VCD=(61.42, 40.16, 50.79),
                  DoLA=(59.84, 47.24, 53.54), OPERA=(65.35, 36.22, 50.79), ARCD=(61.42, 48.82, 55.11))
CAST_PAPER = {**ARCD_PAPER, 'ARCD': (65.87, 44.54, 52.90), 'CAST': (81.49, 44.90, 59.25)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        h = sha256()
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stable_hash(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode())


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def answer(value):
    return value[0] if isinstance(value, list) else value


def normalized_answer(value):
    return ' '.join(unicodedata.normalize('NFKC', answer(value)).casefold().split())


def scores(prediction, target, kind):
    target = answer(target)
    substring = float(target.lower() in prediction.lower().strip().strip('.'))
    if kind == 'CLOSED':
        return float(target.lower() in prediction.lower()), substring
    truth = set(re.findall(r'\b\w+\b', target.lower()))
    found = set(re.findall(r'\b\w+\b', prediction.lower()))
    return (len(truth & found) / len(truth) if truth else float(not found)), substring


def aggregate(values):
    groups = {kind: [v for t, v in values if t == kind] for kind in ('CLOSED', 'OPEN')}
    closed, opened = (100 * mean(groups[k]) if groups[k] else None for k in groups)
    return dict(n=len(values), n_closed=len(groups['CLOSED']), n_open=len(groups['OPEN']),
                closed=closed, open=opened, overall=100 * mean(v for _, v in values) if values else None,
                macro=mean((closed, opened)) if closed is not None and opened is not None else None)


def get_regions(archive):
    return json.loads(archive.read('annotations/test_region.json'))


def get_sample(path):
    with ZipFile(path) as archive:
        require(archive.testzip() is None, 'eval.zip CRC failure')
        member = archive.read('SLAKE_test_254_new.json')
    return json.loads(member), digest(member)


def archived_results(root):
    results, checks, archived_inputs = {}, {}, {}
    for job, (expected, methods) in JOBS.items():
        path = root / job / f'slake-decoding-{job}.tar.gz'
        require(file_hash(path) == expected, f'Job {job}: wrong archive')
        with tarfile.open(path) as bundle:
            names = [m.name for m in bundle.getmembers() if m.isfile()]
            require(len(set(names)) == len(names), f'Job {job}: duplicate members')
            hashes = {n: h for h, n in (line.split(maxsplit=1)
                      for line in bundle.extractfile('SHA256SUMS').read().decode().splitlines())}
            require(set(hashes) == set(names) - {'SHA256SUMS'}, f'Job {job}: manifest coverage')
            for name, observed in hashes.items():
                require(digest(bundle.extractfile(name).read()) == observed, f'{job}: {name} hash')
            report = json.load(bundle.extractfile('report.json'))
            require(report['job'] == job and report['status'] == 'SLAKE_VERIFIED', job)
            paired = {r['sample_id']: r for r in json.load(bundle.extractfile('paired-scores.json'))}
            available = json.load(bundle.extractfile('outputs.json'))
            checks[job] = dict(path=str(path), sha256=expected, manifest_members=len(hashes),
                               fixture=report['fixture'], plan=report['plan'])
            for method in methods:
                rows = [r for r in available if r['method'] == method]
                require(len(rows) == len(paired) == 1061, method)
                results[method] = {r['sample_id']: (r, paired[r['sample_id']]) for r in rows}
                require(len(results[method]) == 1061, f'{method}: duplicate sample IDs')
                for r in rows:
                    old = archived_inputs.setdefault(r['sample_id'], r['input_sha256'])
                    require(old == r['input_sha256'], f'{method}: shared input receipt mismatch')
    return results, checks


def image_id(name):
    found = re.search(r'xmlab[0-9]+', name)
    require(found is not None, f'Missing SLAKE image ID: {name}')
    return found[0]


def prompt(question):
    return '<|image_1|>\n' + question


def identity(row, public):
    return (image_id(row['image_ids'][0] if public else row['img_name']), row['question'])


def audit(args):
    for name, expected in SOURCES.items():
        require(file_hash(args.inputs / name) == expected, f'Wrong input: {name}')
    with ZipFile(args.plan) as archive:
        require(archive.testzip() is None, 'STEP80 plan ZIP CRC failure')
        plan = json.loads(archive.read('results/plan.json'))
    plan_sha = plan.pop('plan_sha256')
    require(stable_hash(plan) == plan_sha, 'STEP80 plan SHA mismatch')
    sample, member_sha = get_sample(args.inputs / 'eval.zip')
    index, full_by_key = defaultdict(list), {}
    for split in ('train', 'validation', 'test'):
        for row in read(args.inputs / f'slake-{split}.json'):
            index[identity(row, False)].append((split, row))
    archives, checks = archived_results(args.archives)
    qids = {row['qid'] for group in index.values() for _, row in group}
    require(len(qids) == sum(map(len, index.values())), 'Duplicate original SLAKE QID')
    with ZipFile(args.inputs / 'slake-region.zip') as region_zip:
        require(region_zip.testzip() is None, 'ARCD region ZIP CRC failure')
        region_idx = defaultdict(list)
        for split, member in [('train', 'train'), ('validation', 'val'), ('test', 'test')]:
            for row in json.loads(region_zip.read(f'annotations/{member}_region.json')):
                region_idx[row['idx']].append((split, row))
        images = {row['image_ids'][0] for row in sample}
        images.update(Path(case['original_image_file']).parent.name + '.jpg' for case in plan['cases'])
        image_hashes = {name: digest(region_zip.read('images/' + name)) for name in images}
        mask_hashes = {name: digest(region_zip.read(f'masks/{Path(name).stem}_mask.png')) for name in images}

    for case in plan['cases']:
        key = image_id(case['original_image_file']), case['question']
        [(split, row)] = index[key]
        require(split == 'test' and row['q_lang'] == 'en' and row['answer_type'] == case['answer_type'],
                'Frozen plan and original test differ')
        require(image_hashes[key[0] + '.jpg'] == case['image_sha256'], 'Public and frozen image bytes differ')
        require(key not in full_by_key, 'Duplicate test image-question pair')
        full_by_key[key] = case, row
    require(len(full_by_key) == 1061 and set(full_by_key) ==
            {k for k, vals in index.items() if any(s == 'test' and r['q_lang'] == 'en' for s, r in vals)},
            'Full evaluation does not cover the English SLAKE test')

    evidence = read(args.roi_evidence) if args.roi_evidence else {}
    require(not evidence or evidence['member_sha256'] == member_sha, 'ROI evidence references different sample')
    roi_evidence = evidence.get('rows', {})
    rows = []
    for item in sample:
        key = identity(item, True)
        candidates = index[key]
        region_candidates = region_idx[item['idx']]
        exact_regions = [(split, region) for split, region in region_candidates if identity(region, True) == key]
        origin_splits = {split for split, _ in candidates}
        valid_regions = [(split, region) for split, region in exact_regions if split in origin_splits]
        region_split = valid_regions[0][0] if len(valid_regions) == 1 else None
        options = [r['qid'] for _, r in candidates]
        row = dict(idx=item['idx'], image=item['image_ids'][0], question=item['question'],
                   answer=item['answer'], released_type=item['answer_type'], released_split=item['split'],
                   released_language=item.get('q_lang'), region_split=region_split, region_idx_candidates=len(region_candidates),
                   region_idx_image_question_candidates=len(exact_regions),
                   qid_candidates=options, roi=item['template_arguments'], regions_mask_sha256=mask_hashes[item['image_ids'][0]],
                   image_sha256=image_hashes[item['image_ids'][0]], reused_methods=[])
        rows.append(row)
        if region_split is None:
            if exact_regions:
                row['match'] = 'ambiguous'
            elif not region_candidates:
                row['match'] = 'unmatched'
            elif any(identity(region, True)[0] == key[0] for _, region in region_candidates):
                row['match'] = 'question_or_prompt_differs'
            else:
                row['match'] = 'image_differs'
            continue
        if len(candidates) != 1:
            row['match'] = 'ambiguous' if candidates else 'unmatched'
            continue
        split, original = candidates[0]
        require(split == region_split, f'Region and original split disagree for {item["idx"]}')
        sampled_type = item['answer_type'].upper() if item['answer_type'] else original['answer_type']
        row.update(qid=original['qid'], original_split=split, original_type=original['answer_type'],
                   original_language=original['q_lang'], original_answer=original['answer'],
                   sampled_type=sampled_type, type_changed=sampled_type != original['answer_type'],
                   answer_differs=answer(item['answer']).lower() != original['answer'].lower(),
                   normalized_answer_differs=normalized_answer(item['answer']) != normalized_answer(original['answer']),
                   prompt_content=prompt(item['question']))
        if key not in full_by_key:
            row['match'] = 'unmatched'
            row['reason'] = f'original_{split}'
            continue
        case, _ = full_by_key[key]
        match = 'answer_differs' if row['answer_differs'] else 'exact'
        if match == 'exact' and row['type_changed']:
            match = 'answer_type_differs'
        row.update(match=match, sample_id=case['id'],
                   prompt_identical=prompt(case['question']) == row['prompt_content'],
                   archived_ids_sha256=case['existing_input_identity']['ids_sha256'])
        require(row['prompt_identical'], 'Refusing to rescore a different prompt')
        row['reused_methods'] = [m for m in archives if m != 'ARCD']
        if str(item['idx']) in roi_evidence:
            proof = roi_evidence[str(item['idx'])]
            require(proof['sample_id'] == case['id'], 'ROI evidence sample ID mismatch')
            row['arcd_conditioning'] = proof
            if proof['conditioning_identical']:
                row['reused_methods'].append('ARCD')

    require(len(rows) == len({r['idx'] for r in rows}) == 254, 'Unexpected public sample size or duplicate IDs')
    image_question_counts = Counter(identity(r, True) for r in sample)
    require(all(n == 1 for n in image_question_counts.values()), 'Duplicate image-question in sample')
    geometry = Counter((r['roi']['attribute'], '0' in r['roi'].get('mask_value', {})) for r in rows)
    counts = dict(n=len(rows), images=len({r['image'] for r in rows}), duplicate_image_questions=0,
                  duplicated_question_only=sum(n - 1 for n in Counter(r['question'] for r in rows).values()),
                  released_types=dict(Counter(str(r['released_type']) for r in rows)),
                  sampled_types=dict(Counter(r.get('sampled_type', 'unknown') for r in rows)),
                  original_types=dict(Counter(r.get('original_type', 'unknown') for r in rows)),
                  languages=dict(Counter(r.get('original_language', 'unknown') for r in rows)),
                  released_language_missing=sum(r['released_language'] is None for r in rows),
                  type_changed=sum(r.get('type_changed', False) for r in rows),
                  changed_answers=sum(r.get('answer_differs', False) for r in rows),
                  normalized_changed_answers=sum(r.get('normalized_answer_differs', False) for r in rows),
                  by_original_split=dict(Counter(r.get('original_split', 'unknown') for r in rows)),
                  match=dict(Counter(r['match'] for r in rows)),
                  bbox_present=sum('0' in r['roi'].get('bbox', {}) for r in rows),
                  mask_values_present=sum(value for (_, present), value in geometry.items() if present),
                  geometry={f'{attr}:label_{present}': n for (attr, present), n in geometry.items()})
    results, per_item = {}, []
    full = {case['id']: (row, case) for case, row in full_by_key.values()}
    common = set.intersection(*({r['idx'] for r in rows if method in r['reused_methods']} for method in archives))
    for method, predictions in archives.items():
        def summarize(items):
            return {metric: aggregate([(t, v[i]) for t, v in items])
                    for i, metric in enumerate(('CAST', 'ARCD_public'))}

        full_values, selected, sampled, restored, common_sampled, paired_refs = [], [], [], [], [], []
        eligible_original, eligible_retyped = [], []
        for sid, (prediction, saved) in predictions.items():
            original, case = full[sid]
            require(saved['answer_type'] == original['answer_type'] and saved['image_sha256'] == case['image_sha256'],
                    f'Archived case identity mismatch: {sid}')
            v = scores(prediction['prediction'], original['answer'], original['answer_type'])
            require(abs(v[0] - saved['scores'][method]) < 1e-12, f'Frozen score mismatch: {method}/{sid}')
            full_values.append((original['answer_type'], v))
        for row in rows:
            sid = row.get('sample_id')
            if not sid:
                continue
            prediction = predictions[sid][0]['prediction']
            old = scores(prediction, row['original_answer'], row['original_type'])
            new = scores(prediction, row['answer'], row['sampled_type'])
            selected.append((row['original_type'], old))
            if method not in row['reused_methods']:
                continue
            eligible_original.append((row['original_type'], old))
            eligible_retyped.append((row['sampled_type'], scores(prediction, row['original_answer'], row['sampled_type'])))
            sampled.append((row['sampled_type'], new))
            restored.append((row['original_type'], scores(prediction, row['answer'], row['original_type'])))
            if row['idx'] in common:
                common_sampled.append((row['sampled_type'], new))
            if row['sampled_type'] == row['original_type']:
                paired_refs.append((row['sampled_type'], old, new))
            per_item.append(dict(method=method, sample_id=sid, idx=row['idx'], original_type=row['original_type'],
                                 sampled_type=row['sampled_type'], original_scores=old, sampled_scores=new))
        # Bounds for all 254 when the unidentified item score can be anything in [0, 1].
        bounds = {}
        for name, selected_type in [('closed', 'CLOSED'), ('open', 'OPEN'), ('overall', None)]:
            total = sum(selected_type is None or r['sampled_type'] == selected_type for r in rows)
            eligible = [v for t, v in sampled if selected_type is None or t == selected_type]
            subtotal = sum(v[0] for v in eligible)
            bounds[name] = [100 * subtotal / total, 100 * (subtotal + total - len(eligible)) / total]
        results[method] = dict(full=summarize(full_values), overlap_fixed_labels=summarize(selected),
                               eligible_fixed_labels=summarize(eligible_original),
                               eligible_retyped_only=summarize(eligible_retyped), sampled=summarize(sampled), sampled_original_types=summarize(restored),
                               common_sampled=summarize(common_sampled), sampled254_CAST_bounds=bounds,
                               same_type_reference_effect=dict(
                                   original=summarize([(t, old) for t, old, _ in paired_refs]),
                                   published=summarize([(t, new) for t, _, new in paired_refs])))
    # Arithmetic checks use the printed two-decimal values, independent of any score implementation.
    closed = [Decimal(str(ARCD_PAPER[m][0])) for m in ARCD_PAPER]
    fits = [n for n in range(1, 255) if all(any(round(Decimal(100*k)/n, 2) == p for k in range(n+1)) for p in closed)]
    output = dict(source_checks=checks, inputs=SOURCES, sample_sha256=member_sha, step80_plan_sha256=plan_sha,
                  audit=counts, closed_common_denominators_up_to_254=fits, common_indices=sorted(common),
                  arcd_paper=ARCD_PAPER, cast_paper=CAST_PAPER, methods=results)
    write(args.out / 'cpu-results.json', output)
    write(args.out / 'matching-manifest.json', rows)
    write(args.out / 'unmatched-or-ambiguous.json', [r for r in rows if r['match'] not in ('exact', 'answer_differs', 'answer_type_differs')])
    write(args.out / 'paired-rescores.json', per_item)
    write(args.out / 'additional-inference.json', {
        m: [r['idx'] for r in rows if m not in r['reused_methods']] for m in archives})
    print(json.dumps(counts, ensure_ascii=False))
    print(f'CPU_AUDIT_PASS full_rescored={sum(len(v) for v in archives.values())} common={len(common)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'inputs')
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--roi-evidence', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    audit(parser.parse_args())
