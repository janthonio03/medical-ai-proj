"""Prepare, submit, resume, monitor, and verify unchanged official ARCD CLI on Ariel."""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import fcntl
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from audit import ROOT, aggregate, answer, file_hash, read, require, scores, stable_hash, write
from prepare import CHECKPOINT_DIR, EVALUATOR, PROCESSOR, official_identity

WORK = ROOT / 'work'
REPO = ROOT / 'upstream/ARegionCD'
MODEL = WORK / 'Phi35_ARCD'
RUNS = WORK / 'runs'
PARTITION = 'debug_ugrad'
ACCOUNT = 'ugrad'
QOS = 'qos_janthonio03_2026_2'
NODES = {f'ariel-v{i}' for i in range(6, 13)}
DEPENDENCIES = {'torch':'2.3.0', 'torchvision':'0.18.0', 'transformers':'4.43.0',
                'accelerate':'0.30.0', 'flash-attn':'2.5.8', 'peft':'0.11.1'}


def command(*args, timeout=60):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def check_source():
    require(official_identity(REPO) == read(WORK / 'official-source.json'), 'Official source SHA mismatch')


def source_config():
    assets = read(WORK / 'checkpoints.json')
    require(all(Path(name).is_relative_to(CHECKPOINT_DIR) for name in assets), 'Unexpected checkpoint paths')
    return assets


def dependencies():
    require(sys.version_info >= (3, 10), 'ARCD requires Python 3.10 or later')
    versions = {name:metadata.version(name) for name in DEPENDENCIES}
    for name, version in versions.items():
        require(version.split('+')[0] == DEPENDENCIES[name],
                f'{name}={version}, expected {DEPENDENCIES[name]}')
    return versions


def initialize():
    # Maintains the GPU environment and checkpoint paths from previously verified Ariel jobs.
    if not REPO.is_dir():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        command('git', 'init', '-q', str(REPO))
    if not (REPO / EVALUATOR).exists():
        command('git', '-C', str(REPO), 'fetch', str(ROOT / 'ARegionCD.bundle'), 'HEAD')
        command('git', '-C', str(REPO), 'checkout', '-q', '--detach', 'FETCH_HEAD')
    check_source()
    assets = read(WORK / 'assets.json')
    require(all(file_hash(WORK / name) == sha for name, sha in assets.items()), 'Staged assets changed')
    import cv2
    from PIL import Image
    versions = dependencies()
    print('Ariel image dependencies', 'opencv', cv2.__version__, 'Pillow', Image.__version__)
    receipt = source_config()
    require(all(Path(name).is_file() and Path(name).stat().st_size == info['size']
                and file_hash(Path(name)) == info['sha256'] for name, info in receipt.items()),
            'Ariel model/LoRA files differ from the verified reference')
    MODEL.mkdir(exist_ok=True)
    for name in receipt:
        path = Path(name)
        if path.parent.name.startswith('microsoft') and path.name != 'processing_phi3_v.py':
            link = MODEL / path.name
            if not link.is_symlink():
                link.symlink_to(path)
            require(link.resolve() == path.resolve(), f'Incorrect model link: {link}')
    processor = MODEL / 'processing_phi3_v.py'
    expected_proc = read(WORK / 'official-source.json')['files'][PROCESSOR]
    if not processor.exists():
        shutil.copyfile(REPO / PROCESSOR, processor)
    require(file_hash(processor) == expected_proc, 'Wrong staged official processor')
    write(WORK / 'environment.json', dict(versions=versions, model_assets=receipt,
                                          official_processor_sha256=expected_proc))
    print('ARIEL_INSTALL_PASS official source, processor, model and LoRA hashes verified')


def walltime(value):
    if value.lower() in ('unlimited', 'infinite', 'partition_limit', 'n/a', ''):
        return None
    day, sep, value_after_sep = value.rpartition('-')
    vals = list(map(int, (value_after_sep if sep else value).split(':')))
    if len(vals) == 1:
        vals.append(0)
    return (int(day) * 86400 if sep else 0) + sum(n * 60**i for i,n in enumerate(reversed(vals)))


def queue():
    return command('squeue', '-r', '-h', '-u', os.environ['USER'], '-o', '%i|%T|%b')


def reserved_gpus(records):
    total = 0
    for line in records.splitlines():
        job, state, gres = line.split('|', 2)
        if state in ('COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT'):
            continue
        details = command('scontrol', 'show', 'job', '-o', job)
        counts = []
        for tres in re.findall(r'\b(?:ReqTRES|AllocTRES|TRES)=(\S+)', details):
            generic = re.search(r'(?:^|,)gres/gpu=(\d+)(?=,|$)', tres)
            typed = re.findall(r'(?:^|,)gres/gpu:[^,=]+=(\d+)(?=,|$)', tres)
            counts.append(int(generic[1]) if generic else sum(map(int, typed)))
        require(counts, f'Cannot verify GPU reservation for {job}')
        n = max(counts)
        require(n > 0 or ('gpu' not in gres.lower() and not re.search(r'TresPer\S+=\S*gpu', details, re.I)),
                f'Cannot determine total reserved GPUs for {job}')
        total += n
    return total


def resources():
    assoc = command('sacctmgr', '-nP', 'show', 'assoc', 'where', 'user=' + os.environ['USER'],
                    'account=' + ACCOUNT, 'format=Account,QOS')
    require(any(r.split('|')[0] == ACCOUNT and QOS in r.split('|')[1].split(',')
                for r in assoc.splitlines() if '|' in r), 'Ariel account/QoS association differs')
    qos = command('sacctmgr', '-nP', 'show', 'qos', 'where', 'name=' + QOS,
                  'format=Name,MaxTRESPU,MaxWall').splitlines()
    require(len(qos) == 1 and qos[0].split('|')[0] == QOS, 'Cannot determine Ariel QoS limits')
    qos_parts = qos[0].split('|')
    cap = min([4] + list(map(int, re.findall(r'gres/gpu(?::normal)?=(\d+)', qos_parts[1]))))
    used = reserved_gpus(queue())
    nodes, free = {}, 0
    raw = command('sinfo', '-N', '-h', '-p', PARTITION, '-o', '%N|%T|%G|%l')
    for line in raw.splitlines():
        name, state, gres, limit = (part.strip() for part in line.split('|'))
        if name not in NODES or not re.fullmatch(r'(idle|mixed|allocated)', state, re.I):
            continue
        n = re.search(r'gpu:normal:(\d+)', gres)
        if n is None:
            continue
        detail = command('scontrol', 'show', 'node', '-o', name)
        counted = re.search(r'\bGresUsed=(\S+)', detail)
        allocated = re.search(r'gpu:normal:(\d+)', counted[1]) if counted else None
        if allocated is None:
            tres = re.search(r'\bAllocTRES=(\S+)', detail)
            allocated = re.search(r'(?:^|,)gres/gpu=(\d+)', tres[1]) if tres else None
        extra = int(n[1]) - (int(allocated[1]) if allocated is not None else int(n[1]))
        if state.lower() == 'idle' and allocated is None:
            extra = int(n[1])
        free += max(extra, 0)
        nodes[name] = walltime(limit)
    require(nodes, f'No eligible {PARTITION} nodes with gpu:normal in ariel-v6..v12')
    all_nodes = {r.split('|')[0].strip() for r in raw.splitlines()}
    limits = [t for t in (walltime(qos_parts[2]), *nodes.values()) if t is not None]
    out = dict(partition=PARTITION, account=ACCOUNT, qos=QOS, reserved_gpu=used, cap=cap,
               free_gpu=free, available_workers=max(0, min(free, cap - used)),
               eligible_nodes=sorted(nodes), exclude=sorted(all_nodes - set(nodes)),
               max_wall_seconds=min(limits) if limits else None)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def select_smoke(items, cohort):
    groups, selected = set(), []
    for row in items:
        attr = row['data']['template_arguments']['attribute']
        key = row['kind'], attr
        if key not in groups:
            groups.add(key)
            selected.append(row)
    if cohort == 'sampled':
        proof = read(WORK / 'roi-evidence.json')['rows']
        changed = next((r for r in items if r not in selected
                        and proof.get(str(r['data']['idx']), {}).get('sampled_text_tokens', 0) > 0), None)
        if changed:
            selected.append(changed)
        outsiders = [r for r in items if r['old_sid'] is None and r not in selected]
        selected.extend(outsiders[:2])
    return sorted(selected, key=items.index)


def dedup_candidates(sampled):
    proof = read(WORK / 'roi-evidence.json')['rows']
    return {r['id']:r['old_sid'] for r in sampled if r['old_sid'] is not None
            and proof[str(r['data']['idx'])]['full_vs_sampled_official_inputs_equal_on_cpu']}


def dedup_controls(sampled, candidates):
    return {next(r['id'] for r in sampled if r['kind']==kind and r['id'] in candidates):
            kind for kind in ('CLOSED','OPEN')}


def plan_shards(phase, size=None):
    plan_path = RUNS / phase / 'plan.json'
    asset_hashes = read(WORK / 'assets.json')
    installed = read(WORK / 'environment.json')
    if plan_path.exists():
        result = read(plan_path)
        require(result['assets'] == asset_hashes and result['environment'] == installed,
                'Staged inputs or environment changed')
        require(size is None or result['chunk_size'] == size, 'Resume uses the existing chunk size')
        return result
    require(phase == 'smoke' or size is not None and size > 0, 'Set a positive full-run chunk size')
    cohorts = {k:read(WORK / f'{k}.json') for k in ('full','sampled')}
    candidates = dedup_candidates(cohorts['sampled'])
    controls = dedup_controls(cohorts['sampled'], candidates)
    reuse, smoke_pair_ids = {}, {}
    if phase == 'full':
        smoke = read(RUNS / 'smoke' / 'verified.json')
        if smoke['dedup_witness']['passed']:
            reuse = candidates
    else:
        smoke_pair_ids = {sid:candidates[sid] for sid in controls}
    shards = []
    for cohort, items in cohorts.items():
        require(file_hash(WORK / f'{cohort}.json') == asset_hashes[f'{cohort}.json'], 'Cohort manifest mismatch')
        if phase == 'smoke':
            selected = {r['id'] for r in select_smoke(items, cohort)}
            selected.update(smoke_pair_ids if cohort=='sampled' else smoke_pair_ids.values())
            items = [r for r in items if r['id'] in selected]
            width = len(items)
        else:
            if cohort=='sampled':
                items = [r for r in items if r['id'] not in reuse]
            width = size
        for start in range(0, len(items), width):
            shards.append(dict(cohort=cohort, rows=items[start:start+width]))
    result = dict(phase=phase, chunk_size=size, assets=asset_hashes, environment=installed, shards=shards,
                  sampled_reuse=reuse, smoke_pairs=smoke_pair_ids)
    write(plan_path, result)
    return result


def load_shard(phase, index):
    plan = read(RUNS / phase / 'plan.json')
    return plan['shards'][index]


def workdir(phase, index):
    return RUNS / phase / 'shards' / str(index)


def check_outputs(path, shard):
    doc = read(path)
    rows = doc['sample info']
    require(len(rows) == len(shard['rows']), 'Incomplete or duplicated official outputs')
    answers = []
    image_id = {item['data']['image_ids'][0]: i for i, item in enumerate(shard['rows'])}
    for row, item in zip(rows, shard['rows']):
        data = item['data']
        require(row['question'] == data['question'] and row['answer'] == data['answer']
                and row['image_id'] == image_id[data['image_ids'][0]]
                and isinstance(row['prediction'], str)
                and 1 <= len(row['token_preds']) == len(row['token_probs']) <= 256,
                f'Output identity or token coverage changed: {item["id"]}')
        expected = answer(row['answer']).lower() in row['prediction'].lower()
        require(row['acc'] == int(expected), f'Official substring score mismatch: {item["id"]}')
        answers.append(expected)
    require(abs(doc['acc'] - mean(answers)) < 1e-10, 'Official aggregate accuracy differs')
    return rows


def valid(phase, index, shard):
    directory = workdir(phase, index)
    artifact = directory / 'complete.json'
    if not artifact.exists():
        return False
    body = read(artifact)
    require(body['shard'] == stable_hash(shard)
            and body['source'] == read(WORK / 'official-source.json')['commit']
            and body['result_sha256'] == file_hash(directory / 'result.json'),
            f'Shard {index} completed file identity changed')
    check_outputs(directory / 'result.json', shard)
    if phase == 'smoke':
        require(body['diagnostic_sha256'] == file_hash(directory / 'diagnostic.json'), 'Smoke receipt differs')
    return True


def cli(input_path, result_path):
    return ['--model_name_or_path', str(MODEL), '--use_flash_attention', '--bf16', '--use_lora',
            '--lora_path', str(Path(CHECKPOINT_DIR) / 'ecoxial2007__Phi-3.5V-Med'),
            '--input_path', str(input_path), '--save_path', str(result_path),
            '--img_root', str(WORK / 'SLAKE'), '--num_crops', '16', '--num_beams', '1',
            '--max_new_tokens', '256', '--cfg', '1.5', '--attn', '3.0', '--perturb_weight', '0.01', '--no-tqdm']


def worker(phase, ticket, index):
    check_source()
    require(dependencies() == read(WORK / 'environment.json')['versions'], 'Worker dependencies changed')
    require(file_hash(MODEL / 'processing_phi3_v.py') == read(WORK / 'environment.json')['official_processor_sha256'],
            'Worker processor hash changed')
    shard = load_shard(phase, index)
    assets = read(WORK / 'assets.json')
    names = {row['data']['image_ids'][0] for row in shard['rows']}
    for name in names:
        for relative in (f'SLAKE/images/{name}', f'SLAKE/new_masks/{Path(name).stem}_mask.png'):
            require(file_hash(WORK / relative) == assets[relative], f'Input file changed: {relative}')
    directory = workdir(phase, index)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if valid(phase, index, shard):
            return
        attempt = directory / ('attempt-' + ticket)
        attempt.mkdir()
        write(attempt / 'input.json', [r['data'] for r in shard['rows']])
        official = REPO / EVALUATOR
        paths = [str(REPO), str(REPO.parent)]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE='1')
        # Accelerate 0.30 treats a defined LOCAL_RANK as a request for distributed initialization.
        # With separate array tasks, the upstream evaluator's default single-rank values apply.
        for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
                    'PMI_SIZE', 'OMPI_COMM_WORLD_SIZE', 'MV2_COMM_WORLD_SIZE'):
            env.pop(key, None)
        result = attempt / 'result.json'
        invocation = [sys.executable, '-B', str(official)]
        if phase == 'smoke':
            invocation = [sys.executable, '-B', str(ROOT / 'smoke.py'), str(attempt / 'diagnostic.json'), str(official)]
        invocation += cli(attempt / 'input.json', result)
        state = dict(job=os.environ.get('SLURM_JOB_ID'), ticket=ticket, started=time.time(),
                     evaluation_started=None, generated=0, state='running', log=str(attempt / 'worker.log'))
        write(attempt / 'progress.json', state)
        try:
            with subprocess.Popen(invocation, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as proc, (
                    attempt / 'worker.log').open('x', buffering=1) as log:
                for line in proc.stdout:
                    log.write(line)
                    print(line, end='', flush=True)
                    if line.startswith('evaluating on '):
                        state['evaluation_started'] = time.time()
                        write(attempt / 'progress.json', state)
                    if line.startswith('Prediction:'):
                        state['generated'] += 1
                        write(attempt / 'progress.json', state)
                code = proc.wait()
            require(code == 0, f'Official evaluation exited {code}')
            check_outputs(result, shard)
            check_source()
            body = dict(shard=stable_hash(shard), source=read(WORK / 'official-source.json')['commit'],
                        result_sha256=file_hash(result), job=state['job'], ticket=ticket,
                        evaluation_seconds=(time.time() - state['evaluation_started']) if state['evaluation_started'] else None)
            if phase == 'smoke':
                diagnostic = attempt / 'diagnostic.json'
                body['diagnostic_sha256'] = file_hash(diagnostic)
                shutil.copyfile(diagnostic, directory / 'diagnostic.json')
            shutil.copyfile(result, directory / 'result.json')
            write(directory / 'complete.json', body)
            state['state'] = 'complete'
        except Exception:
            state['state'] = 'failed'
            raise
        finally:
            write(attempt / 'progress.json', state)


def submit_prepared(args, runs, job_name, script, pending_shards):
    phase = args.phase
    require(1 <= args.workers <= 4 and 0 < args.minutes <= 6*24*60,
            'Use 1–4 workers and a walltime of at most six days')
    runs.mkdir(exist_ok=True)
    with (WORK / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not command('squeue', '-h', '-u', os.environ['USER'], '-n', job_name, '-o', '%A'),
                'An array for this experiment is already active')
        inflight = runs / 'submit-in-flight.json'
        require(not inflight.exists(), f'Unresolved prior sbatch receipt: {inflight}')
        pending = pending_shards()
        if not pending:
            print('All shards already completed. Run verify.')
            return
        resource = resources()
        require(resource['max_wall_seconds'] is None or args.minutes * 60 <= resource['max_wall_seconds'],
                'Requested walltime exceeds current partition/QoS limit')
        slots = min(args.workers, resource['available_workers'], len(pending))
        require(slots > 0, 'No eligible free GPU or concurrent quota')
        ticket = str(time.time_ns())
        path = runs / phase / 'submissions' / f'{ticket}.json'
        logdir = runs / phase / 'slurm'
        logdir.mkdir(parents=True, exist_ok=True)
        array = ','.join(map(str, pending)) + '%' + str(slots)
        options = ['--parsable', '--job-name=' + job_name, f'--partition={PARTITION}',
                   f'--account={ACCOUNT}', f'--qos={QOS}', f'--chdir={ROOT}', '--nodes=1', '--ntasks=1',
                   '--gres=gpu:normal:1', '--cpus-per-task=4', '--mem=40G', '--no-requeue',
                   f'--time={args.minutes}', f'--array={array}',
                   f'--output={logdir}/%A_%a.out', f'--error={logdir}/%A_%a.err']
        if resource['exclude']:
            options.append('--exclude=' + ','.join(resource['exclude']))
        job = [str(ROOT / script), phase, ticket]
        print(command('sbatch', '--test-only',
                      *(option for option in options if not option.startswith('--array=')), *job))
        write(inflight, dict(ticket=ticket, phase=phase, requested=pending, submitted_options=options))
        response = command('sbatch', *options, *job)
        job_id = response.split(';')[0]
        require(job_id.isdecimal(), f'Unexpected sbatch response: {response}')
        write(path, dict(ticket=ticket, phase=phase, job_id=job_id, requested=pending, workers=slots,
                         resource=resource, time_unix=time.time(), log=str(logdir)))
        inflight.unlink()
        print('SUBMITTED', job_name, job_id, phase, 'workers', slots, 'logs', logdir, flush=True)


def submit(args):
    phase = args.phase
    check_source()
    require(read(WORK / 'environment.json')['versions'] == dependencies(), 'Run install first')
    if phase == 'full':
        require((RUNS / 'smoke' / 'verified.json').exists(), 'Verify smoke before full submission')
        require(args.chunk is not None or (RUNS / phase / 'plan.json').exists(), 'Set --chunk on first full run')

    def pending():
        plan = plan_shards(phase, args.chunk)
        return [i for i,s in enumerate(plan['shards']) if not valid(phase,i,s)]

    submit_prepared(args, RUNS, 'arcd-official-v2', 'job.sh', pending)


def accounting(job_id):
    try:
        result = subprocess.run(['sacct', '-nP', '-j', job_id, '--format=JobID%64,State%30,ExitCode,Elapsed'],
                                capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return {'available': False, 'rows': [], 'error': 'sacct timed out'}
    return dict(available=result.returncode == 0 and bool(result.stdout.strip()),
                rows=result.stdout.splitlines(), error=result.stderr.strip())


def submissions(phase):
    return [read(f) for f in sorted((RUNS / phase / 'submissions').glob('*.json'))]


def hms(seconds):
    hours, remainder = divmod(round(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'


def status(phase):
    plan_file = RUNS / phase / 'plan.json'
    require(plan_file.exists(), 'No plan for this phase')
    plan = read(plan_file)
    history = submissions(phase)
    latest = history[-1] if history else None
    rows, full_completed = [], set()
    live_attempts, generated, complete, reused, missing, failures, measured = [], 0, 0, 0, 0, 0, []
    for index, shard in enumerate(plan['shards']):
        covered = len(shard['rows'])
        done = valid(phase, index, shard)
        directory = workdir(phase, index)
        attempts = sorted(directory.glob('attempt-*/progress.json'))
        entry = read(attempts[-1]) if attempts else None
        if done:
            complete += covered
            if shard['cohort']=='full':
                full_completed.update(x['id'] for x in shard['rows'])
            stamp = read(directory / 'complete.json')
            if latest and stamp['ticket'] == latest['ticket'] and stamp['evaluation_seconds']:
                measured.append((covered, stamp['evaluation_seconds']))
            else:
                reused += covered
        else:
            missing += covered
            if entry and entry['state'] == 'failed':
                failures += covered
        rows.append(dict(index=index, cohort=shard['cohort'], n=covered, verified=done, latest_attempt=entry))
    live = {}
    sacct = {'available': False, 'rows': []}
    if latest:
        job = latest['job_id']
        current = subprocess.run(['squeue', '-r', '-h', '-j', job, '-o', '%i|%T'],
                                 capture_output=True, text=True, timeout=20)
        live = {line.split('|', 1)[0]: line.split('|', 1)[1] for line in current.stdout.splitlines() if '|' in line}
        sacct = accounting(job)
        for row in rows:
            if row['verified'] or row['index'] not in latest['requested']:
                continue
            task = job + '_' + str(row['index'])
            row['slurm'] = live.get(task)
            entry = row['latest_attempt']
            accounting_states = [line.split('|')[1] for line in sacct['rows']
                                 if line.startswith(task + '|')]
            reported_failure = any(state.split()[0].rstrip('+') in
                                   {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED'}
                                   for state in accounting_states if state.strip())
            if reported_failure and (not entry or entry['state'] != 'failed'):
                failures += row['n']
            if entry and entry['ticket'] == latest['ticket'] and row['slurm'] == 'RUNNING':
                n = min(entry['generated'], row['n'])
                generated += n
                live_attempts.append(entry)
                if entry['evaluation_started'] and n:
                    measured.append((n, time.time() - entry['evaluation_started']))
    active = len(live_attempts)
    worker_rate = sum(n for n, _ in measured) / sum(sec for _, sec in measured) if measured else None
    seconds = (max(0, missing - generated) / (worker_rate * active)
               if worker_rate and active and not failures else None)
    reason = None
    if seconds is None:
        reason = 'all rows verified' if not missing else (
            'incomplete shards reported failure' if failures else
            'no running workers or insufficient fresh inference observations')
    duplicates = plan.get('sampled_reuse', {})
    dedup_done = sum(sid in full_completed for sid in duplicates.values())
    out = dict(phase=phase, job_id=latest['job_id'] if latest else None, workers_running=active,
               verified=complete+dedup_done, total=complete+missing+len(duplicates),
               remaining_unverified=missing+len(duplicates)-dedup_done,
               gpu_remaining=missing, cross_cohort_reused=dedup_done, generated_in_active_shards=generated,
               rows_in_failed_shards=failures, reused_from_earlier_submissions=reused,
               questions_per_second_per_worker=worker_rate, eta=hms(seconds) if seconds is not None else None,
               expected_completion_KST=(datetime.now(ZoneInfo('Asia/Seoul')) + timedelta(seconds=seconds)).isoformat()
               if seconds is not None else None, no_eta_reason=reason, live_slurm=live, latest_accounting=sacct,
               slurm_log_dir=latest['log'] if latest else None)
    print(json.dumps(out, indent=2))
    for row in rows:
        entry = row['latest_attempt']
        if not row['verified'] and entry and Path(entry['log']).exists():
            lines = command('tail', '-n', '4', entry['log'])
            print(f'shard {row["index"]} ({row["cohort"]}) {entry["state"]} log={entry["log"]}\n{lines}')


def compare_row(item, row, old, sampled_roi, evidence, diagnostic):
    kind, target = item['kind'], item['answer']
    n = len(row['token_preds'])
    value = {'id': item['id'], 'kind': kind, 'reference': target,
             'prediction': row['prediction'], 'tokens': n, 'CAST': scores(row['prediction'], target, kind)[0],
             'ARCD_public': scores(row['prediction'], target, kind)[1],
             'official_native_reference_accuracy': row['acc']}
    sid = item.get('old_sid') if sampled_roi else item['id']
    if sid is None:
        return value
    prior = old[sid]
    condition = (evidence['rows'].get(str(item['data']['idx']), {}).get('conditioning_identical')
                 if sampled_roi else evidence['official_full_inputs'][sid]['roi_text_tokens'] == 0)
    reused_score = scores(prior['prediction'], target, kind)
    value['paired'] = dict(old_sample_id=sid, conditioning_equal_on_cpu=condition,
                          raw_prediction_equal=row['prediction'] == prior['prediction'],
                          normalized_official_format_equal=row['prediction'] == prior['prediction'].strip().strip('.'),
                          tokens_old=len(prior['ids']), tokens_delta=n-len(prior['ids']),
                          CAST_old=reused_score[0], ARCD_public_old=reused_score[1],
                          CAST_delta=value['CAST'] - reused_score[0],
                          ARCD_public_delta=value['ARCD_public'] - reused_score[1])
    if diagnostic:
        tests = {k: diagnostic[k] == prior['frozen'][k]
                 for k in ('ids_sha256', 'pixels_sha256', 'sizes_sha256')}
        value['paired'].update(exact_tokens=diagnostic['ids'] == prior['ids'],
                               archived_input_tensor_hash_match=tests,
                               roi_text_tokens=diagnostic['roi_text_tokens'])
    return value


def verify(phase):
    check_source()
    plan = read(RUNS / phase / 'plan.json')
    old = read(WORK / 'old-arcd.json')
    evidence = read(WORK / 'roi-evidence.json')
    progress, groups = [], {'full':[], 'sampled':[]}
    reports, per_case_traces, full_raw = [], {}, {}
    missing = 0
    for index, shard in enumerate(plan['shards']):
        if not valid(phase, index, shard):
            missing += len(shard['rows'])
            continue
        directory = workdir(phase, index)
        rows = check_outputs(directory / 'result.json', shard)
        diagnostic = read(directory / 'diagnostic.json') if phase == 'smoke' else None
        if diagnostic:
            require(len(diagnostic['cases']) == len(rows), f'Diagnostic coverage mismatch: {index}')
            reports.append(diagnostic)
        progress.append(read(directory / 'complete.json'))
        for j, (item, row) in enumerate(zip(shard['rows'], rows)):
            traced = diagnostic['cases'][j] if diagnostic else None
            if traced:
                per_case_traces[item['id']] = (traced,diagnostic['runtime'],row['prediction'])
                require(traced['question'] == row['question'] and len(traced['ids']) == len(row['token_preds']),
                        f'Smoke receipt result identity differs in {index}/{j}')
            if shard['cohort']=='full':
                full_raw[item['id']] = row
            groups[shard['cohort']].append(compare_row(item, row, old, shard['cohort'] == 'sampled', evidence, traced))
    require(not missing, f'{missing} missing rows. Run status to inspect failed shards.')
    witness = {'passed':False,'pairs':[]}
    if phase == 'smoke':
        for sample_id,full_id in plan['smoke_pairs'].items():
            sa,se,sp = per_case_traces[sample_id]
            fa,fe,fp = per_case_traces[full_id]
            keys = ('ids_sha256','sizes_sha256','pixels_sha256','roi_sha256','ids')
            equal = [k for k in keys if sa[k]==fa[k]]
            env_keys = ('gpu','capability','dtype','version','cuda','backend','do_sample','num_beams',
                        'eos','max_new_tokens','cfg','alpha','beta','crops','processor_sha256')
            witness['pairs'].append(dict(sampled=sample_id,full=full_id,matching_fields=equal,
                              identical=len(equal)==len(keys) and sp==fp and all(se[k]==fe[k] for k in env_keys)))
        witness['passed'] = len(witness['pairs'])==2 and all(r['identical'] for r in witness['pairs'])
    if phase == 'full':
        for item in read(WORK/'sampled.json'):
            same = plan['sampled_reuse'].get(item['id'])
            if same is None:
                continue
            prior = full_raw[same]
            answer_value = item['data']['answer']
            copy = dict(prior, answer=answer_value,
                        acc=int(answer(answer_value).lower() in prior['prediction'].lower()))
            value = compare_row(item,copy,old,True,evidence,None)
            value['official_reused_from_full'] = same
            groups['sampled'].append(value)
        order = {r['id']:i for i,r in enumerate(read(WORK/'sampled.json'))}
        groups['sampled'].sort(key=lambda item:order[item['id']])
        require([len(groups[k]) for k in ('full', 'sampled')] == [1061, 254], 'Full and sampled totals differ')
    require(all(len({r['id'] for r in rows}) == len(rows) for rows in groups.values()), 'Duplicate cases after merge')
    history = submissions(phase)
    outcomes = {r['job_id']: accounting(r['job_id']) for r in history}
    failed, accounting_unconfirmed = [], []
    for index, stamp in enumerate(progress):
        job = stamp['job']
        submission = next((r for r in history if r['ticket'] == stamp['ticket']), None)
        if job is None or submission is None:
            continue
        array_job = submission['job_id']
        report = outcomes[array_job]
        result = [r.split('|') for r in report['rows'] if r.startswith(f'{array_job}_{index}|')]
        if not result:
            accounting_unconfirmed.append(index)
        elif not all(r[1] == 'COMPLETED' and r[2] == '0:0' for r in result):
            failed.append((index, result))
    require(not failed, f'Slurm tasks with verified files have nonzero or in-progress accounting: {failed}')
    summary = {}
    for cohort, rows in groups.items():
        paired = [r for r in rows if 'paired' in r]
        eligible = [r for r in paired if r['paired']['conditioning_equal_on_cpu']]
        summary[cohort] = dict(
            CAST=aggregate([(r['kind'], r['CAST']) for r in rows]),
            ARCD_public=aggregate([(r['kind'], r['ARCD_public']) for r in rows]),
            native_official_accuracy=100 * mean(r['official_native_reference_accuracy'] for r in rows),
            all_paired_n=len(paired),
            all_paired_prediction_matches=sum(r['paired']['raw_prediction_equal'] for r in paired),
            all_paired_CAST_delta=aggregate([(r['kind'], r['paired']['CAST_delta']) for r in paired]),
            equal_conditioning_n=len(eligible),
            comparison_prediction_match=sum(r['paired']['raw_prediction_equal'] for r in eligible),
            comparison_format_match=sum(r['paired']['normalized_official_format_equal'] for r in eligible),
            comparison_mean_token_delta=mean(r['paired']['tokens_delta'] for r in eligible) if eligible else None,
            comparison_CAST_delta=aggregate([(r['kind'], r['paired']['CAST_delta']) for r in eligible]),
            comparison_ARCD_public_delta=aggregate([(r['kind'], r['paired']['ARCD_public_delta']) for r in eligible]))
    receipt = dict(phase=phase, source=read(WORK / 'official-source.json'), shards=progress,
                   tested=summary, smoke=reports, accounting=outcomes, dedup_witness=witness,
                   sampled_reused_from_full=len(plan['sampled_reuse']),
                   accounting_unconfirmed_shards=accounting_unconfirmed, comparisons=groups)
    write(RUNS / phase / 'verified.json', receipt)
    print('OFFICIAL_ARCD_VERIFIED', phase, 'full', len(groups['full']), 'sampled', len(groups['sampled']),
          'missing', missing, 'accounting_missing', len(accounting_unconfirmed))
    print(RUNS / phase / 'verified.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('install')
    subs.add_parser('resources')
    submission = subs.add_parser('submit')
    submission.add_argument('--workers', type=int, required=True)
    submission.add_argument('--minutes', type=int, required=True)
    submission.add_argument('--chunk', type=int)
    for sub in (submission, subs.add_parser('status'), subs.add_parser('verify')):
        sub.add_argument('phase', choices=('smoke', 'full'))
    runner = subs.add_parser('worker')
    runner.add_argument('phase', choices=('smoke', 'full'))
    runner.add_argument('ticket')
    runner.add_argument('index', type=int)
    a = parser.parse_args()
    if a.command == 'install':
        initialize()
    elif a.command == 'resources':
        resources()
    elif a.command == 'submit':
        submit(a)
    elif a.command == 'status':
        status(a.phase)
    elif a.command == 'verify':
        verify(a.phase)
    else:
        worker(a.phase, a.ticket, a.index)
