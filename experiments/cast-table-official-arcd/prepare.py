"""Prepare immutable SLURM inputs and verify official processor conditioning on CPU."""
import argparse
from collections import Counter
from copy import deepcopy
import inspect
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from audit import ROOT, SOURCES, archived_results, digest, file_hash, get_regions, get_sample, identity, prompt, read, require, stable_hash, write

COMMIT = 'ddd220db3950fa6283c2a0ee4e4d0ae52d618138'
EVALUATOR = 'evaluate_ARegion.py'
PROCESSOR = 'checkpoints/Phi-3.5-vision-instruct/processing_phi3_v.py'
OFFICIAL_FILES = (
    'README.md', 'requirements.txt', EVALUATOR, 'evaluate_baseline.py',
    'src/datasets/region_vqa.py', 'src/highlighter_modules/guidance.py',
    'src/highlighter_modules/utils.py', PROCESSOR,
)
CHECKPOINT_DIR = '/nas2/data/janthonio03/maip/cast-rebuild/models'


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


def official_identity(repo):
    result = dict(commit=git(repo, 'rev-parse', 'HEAD'),
                  status=git(repo, 'status', '--porcelain=v1', '--untracked-files=all'),
                  diff=git(repo, 'diff', 'HEAD', '--'),
                  files={name: file_hash(repo / name) for name in OFFICIAL_FILES})
    require(result['commit'] == COMMIT and not result['status'] and not result['diff'],
            'Official source commit or worktree differs')
    return result


def pin(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f'Existing file differs: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(data)


def legacy_geometry(sid, paper, out):
    trace = out['evidence']
    original = paper[sid]
    if trace['roi_rule'] == 'disjoint_mask_public_box':
        annotation = {k: original[k] for k in ('bbox', 'size', 'source')}
        annotation['roi_rule'] = trace['roi_rule']
    else:
        annotation = original
    require(stable_hash(annotation) == trace['annotation_sha256']
            and annotation['source'] == trace['roi_source'] and annotation['roi_rule'] == trace['roi_rule'],
            f'Legacy ROI metadata differs for {sid}')
    return annotation


def convert(entry, annotation, *, keep_objects):
    row = deepcopy(entry)
    t = row['template_arguments']
    require(t['bbox']['0'] == annotation['bbox'] and t['attribute'] == annotation['source'],
            f'Region bbox or source differs for {entry["idx"]}')
    if not keep_objects:
        t['object'] = {}
    if annotation['source'] == 'match':
        if 'mask' in annotation:
            t['mask_value'] = {'0': annotation['mask_value']}
        else:
            # The historical visual ROI here is the published bounding rectangle.
            t['attribute'] = 'merge'
    return row


def stage(args):
    repo = args.repo.resolve()
    upstream = official_identity(repo)
    require(file_hash(args.inputs / 'slake-region.zip') == SOURCES['slake-region.zip'], 'Region archive SHA')
    require(file_hash(args.inputs / 'eval.zip') == SOURCES['eval.zip'], 'Sample archive SHA')
    predictions, _ = archived_results(args.archives)
    sample, member_sha = get_sample(args.inputs / 'eval.zip')
    rows = read(args.audit / 'matching-manifest.json')
    by_idx = {r['idx']: r for r in rows}
    with ZipFile(args.plan) as z:
        plan = json.loads(z.read('results/plan.json'))
    require(stable_hash({k:v for k,v in plan.items() if k != 'plan_sha256'}) == plan['plan_sha256'],
            'Frozen source plan SHA')
    with ZipFile(args.legacy) as z:
        require(z.testzip() is None, 'Reproduction package CRC failure')
        paper = json.loads(z.read('paper_subset.json'))['annotations']
        packed_masks = z.read('paper_roi.zip')
        package = dict(line.split(maxsplit=1)[::-1] for line in z.read('SHA256SUMS').decode().splitlines())
        for name in ('paper_subset.json', 'paper_506523.json', 'paper_roi.zip'):
            require(digest(z.read(name)) == package[name], f'Reproduction package member: {name}')
    with ZipFile(args.inputs / 'slake-region.zip') as region, ZipFile(io.BytesIO(packed_masks)) as masks:
        region_rows = get_regions(region)
        by_key = {identity(r, True): r for r in region_rows}
        require(len(by_key) == len(region_rows) == len(plan['cases']) == 1061, 'Full region cohort')
        original_test = {identity(r, False): r for r in read(args.inputs / 'slake-test.json') if r['q_lang'] == 'en'}
        full, reference = [], {}
        for case in plan['cases']:
            sid = case['id']
            key = Path(case['original_image_file']).parent.name, case['question']
            src = by_key[key]
            original = original_test[key]
            require(original['answer_type'] == case['answer_type'], f'{sid}: label mismatch')
            pred = predictions['ARCD'][sid][0]
            annotation = legacy_geometry(sid, paper, pred)
            if 'mask' in annotation:
                mask = masks.read(annotation['mask'])
                require(digest(mask) == annotation['mask_sha256']
                        and mask == region.read('masks/' + annotation['mask']), f'{sid}: mask bytes differ')
            data = convert(src, annotation, keep_objects=True)
            full.append(dict(id=sid, data=data, answer=original['answer'], kind=case['answer_type'],
                             roi_rule=annotation['roi_rule']))
            if 'annotation_sha256' not in pred['evidence']:
                raise ValueError(f'{sid}: missing legacy ROI evidence')
            reference[sid] = dict(data=convert(src, annotation, keep_objects=False),
                                  frozen=case['existing_input_identity'], trace=pred['evidence'],
                                  prediction=pred['prediction'], ids=pred['ids'], bbox=annotation['bbox'])
        sampled = [dict(id=f'arcd-sampled-{r["idx"]}', data=r, answer=r['answer'],
                        kind=by_idx[r['idx']]['sampled_type'], original_kind=by_idx[r['idx']]['original_type'],
                        old_sid=by_idx[r['idx']].get('sample_id')) for r in sample]
        require(len(sampled) == len({r['id'] for r in sampled}) == 254, 'Sampled coverage')
        imgs = {row['data']['image_ids'][0] for row in full + sampled}
        img_root = args.work / 'SLAKE'
        for name in sorted(imgs):
            m = Path(name).stem + '_mask.png'
            pin(img_root / 'images' / name, region.read('images/' + name))
            # Official reader expects new_masks; release asset directory is masks.
            pin(img_root / 'new_masks' / m, region.read('masks/' + m))
    write(args.work / 'official-source.json', upstream)
    write(args.work / 'full.json', full)
    write(args.work / 'sampled.json', sampled)
    write(args.work / 'old-arcd.json', reference)
    write(args.work / 'cohorts.json', dict(sample_sha256=member_sha, images=len(imgs),
                                          full_types=Counter(r['kind'] for r in full),
                                          sampled_types=Counter(r['kind'] for r in sampled),
                                          full_roi_rules=Counter(r['roi_rule'] for r in full)))
    print('ADAPTER_PASS', len(full), len(sampled), len(imgs))


def tensors(official, processor, row, image_root):
    import numpy as np
    from PIL import Image
    import torch

    t = row['template_arguments']
    name = row['image_ids'][0]
    with Image.open(image_root / 'images' / name) as image, Image.open(
            image_root / 'new_masks' / (Path(name).stem + '_mask.png')) as mask:
        rendered = processor.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt(row['question'])}],
            tokenize=False, add_generation_prompt=True)
        data = processor(text=rendered, images=[image.convert('RGB')], images_mask=[np.array(mask.convert('L'))],
                         bboxes=[tuple(t['bbox']['0'])], mask_values=[t.get('mask_value', {}).get('0', 0)],
                         attribute=[t['attribute']], qs_highlighted_parts=list(t['object'].values()),
                         return_tensors='pt')
    vision = official.generate_bbox_mask(data['bbox_attention_mask'], 4, 4).tolist()
    ids = official.insert_separator(data['prompt_chunks'], data['image_ids_pad'])
    mark = official.insert_separator(data['highlight_attention_mask'], vision)
    ids = torch.tensor([[i for seq in ids for i in seq]], dtype=torch.long)
    mask = torch.tensor([[i for seq in mark for i in seq]], dtype=torch.bool)
    require(ids.shape == mask.shape, 'Mask and token shapes differ')
    return rendered, ids, mask, data['pixel_values'], data['image_sizes']


def tensor_hash(tensor):
    import torch
    return digest(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def conditioning(args):
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(1)
    repo = args.repo.resolve()
    source = official_identity(repo)
    sys.path[:0] = [str(repo), str(repo.parent)]
    import evaluate_ARegion as official

    p = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=True, num_crops=16)
    path = Path(inspect.getfile(type(p)))
    require(file_hash(path) == source['files'][PROCESSOR]
            and p.image_processor.num_crops == 16 and p.tokenizer.eos_token_id == 32000,
            'AutoProcessor did not load official ARCD crop-16/EOS-32000 processor')
    old = read(args.work / 'old-arcd.json')
    full = {r['id']:r['data'] for r in read(args.work / 'full.json')}
    sample = read(args.work / 'sampled.json')
    img_root = args.work / 'SLAKE'
    evidence, all_inputs = {}, {}
    # Cache each image's static file SHA independently of processed pixel receipts.
    image_shas = {path.name:file_hash(path) for path in (img_root / 'images').iterdir()}
    full_inputs = {}
    for sid, data in full.items():
        current_prompt, ids, mask, pixels, sizes = tensors(official, p, data, img_root)
        visual = mask & (ids < 0)
        archived = old[sid]
        count = int(visual.sum())
        hashes = dict(ids_sha256=tensor_hash(ids), pixels_sha256=tensor_hash(pixels), sizes_sha256=tensor_hash(sizes))
        require(image_shas[data['image_ids'][0]] == archived['frozen']['image_sha256']
                and count == archived['trace']['roi_tokens']
                and all(hashes[k] == archived['frozen'][k] for k in ('ids_sha256', 'sizes_sha256')),
                f'{sid}: full official visual input/geometry differs from the fixed archive')
        full_inputs[sid] = dict(prompt_sha256=digest(current_prompt.encode()), **hashes,
                                roi_sha256=tensor_hash(mask), roi_image_tokens=count,
                                roi_text_tokens=int((mask & (ids >= 0)).sum()))
    for row in sample:
        src = row['data']
        idx = str(src['idx'])
        rendered, ids, mask, pixels, sizes = tensors(official, p, src, img_root)
        visual = mask & (ids < 0)
        hashes = dict(ids_sha256=tensor_hash(ids), pixels_sha256=tensor_hash(pixels), sizes_sha256=tensor_hash(sizes))
        all_inputs[idx] = dict(prompt_sha256=digest(rendered.encode()), **hashes, roi_sha256=tensor_hash(mask),
                               roi_text_tokens=int((mask & (ids >= 0)).sum()), roi_image_tokens=int(visual.sum()))
        sid = row['old_sid']
        if sid is None:
            continue
        prior = old[sid]
        require(image_shas[src['image_ids'][0]] == prior['frozen']['image_sha256'], f'{idx}: image bytes differ')
        old_prompt, old_ids, old_mark, old_pixels, old_sizes = tensors(official, p, prior['data'], img_root)
        legacy_mask = old_mark & (old_ids < 0)
        require(int(legacy_mask.sum()) == prior['trace']['roi_tokens'], f'{idx}: legacy ROI token count differs')
        archived_checks = {k:h == prior['frozen'][k] for k,h in hashes.items()}
        input_match = (rendered == old_prompt and torch.equal(ids, old_ids)
                       and torch.equal(pixels, old_pixels) and torch.equal(sizes, old_sizes))
        require(input_match and archived_checks['ids_sha256'] and archived_checks['sizes_sha256'],
                f'{idx}: archived prompt, sizes or paired reconstructed pixels differ')
        native_equal = all_inputs[idx] == full_inputs[sid]
        t, f = src['template_arguments'], full[sid]['template_arguments']
        same_native_fields = all(t.get(k) == f.get(k) for k in ('object', 'attribute', 'bbox', 'mask_value'))
        evidence[idx] = dict(sample_id=sid, full_vs_sampled_official_fields_equal=same_native_fields,
                             full_vs_sampled_official_inputs_equal_on_cpu=native_equal,
                             same_image_prompt_pixels=input_match, archived_tensor_hash_match=archived_checks,
                             bbox_equal=t['bbox']['0'] == prior['bbox'],
                             image_conditioning_identical=torch.equal(visual, legacy_mask),
                             conditioning_identical=torch.equal(mask, legacy_mask),
                             sampled_roi_sha256=tensor_hash(mask), archived_roi_reconstructed_sha256=tensor_hash(legacy_mask),
                             sampled_text_tokens=int((mask & (ids >= 0)).sum()), sampled_visual_tokens=int(visual.sum()),
                             archived_visual_tokens=int(legacy_mask.sum()))
    receipt = dict(member_sha256=read(args.work / 'cohorts.json')['sample_sha256'],
                   processor_file=str(path), processor_sha256=file_hash(path),
                   archived_pixels_sha_match=sum(r['archived_tensor_hash_match']['pixels_sha256'] for r in evidence.values()),
                   rows=evidence, official_sample_inputs=all_inputs, official_full_inputs=full_inputs)
    write(args.out, receipt)
    require(official_identity(repo) == source, 'Official source changed during processor audit')
    print('PROCESSOR_CPU_PASS full', len(full_inputs), 'sampled', len(sample), 'paired', len(evidence),
          'exact_conditioning', sum(r['conditioning_identical'] for r in evidence.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='command', required=True)
    stage_parser = cmd.add_parser('stage')
    for name in ('archives', 'audit', 'plan', 'legacy'):
        stage_parser.add_argument('--' + name, type=Path, required=True)
    stage_parser.add_argument('--inputs', type=Path, default=ROOT / 'inputs')
    cpu_parser = cmd.add_parser('conditioning')
    cpu_parser.add_argument('--model', type=Path, required=True)
    cpu_parser.add_argument('--out', type=Path, required=True)
    for sub in (stage_parser, cpu_parser):
        sub.add_argument('--repo', type=Path, default=ROOT / 'upstream/ARegionCD')
        sub.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    (stage if args.command == 'stage' else conditioning)(args)
