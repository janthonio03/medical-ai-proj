"""Continue the frozen official-ARCD full plan with QoS-sized Slurm arrays."""
import argparse
from datetime import datetime
import fcntl
import json
import os
import re
import subprocess
import time

import ariel
from audit import read, require, write

PHASE = 'full'
JOB_NAME = 'arcd-official-v2'
INTERVAL = 25
RESULT_GRACE = 300
RESULT_POLL = 10
SUBMIT_DENIAL = re.compile(r'\b(?:QOS|Assoc)\w*MaxSubmit\w*Limit\b', re.IGNORECASE)


def active_arrays():
    rows = ariel.command('squeue', '-a', '-r', '-h', '-u', os.environ['USER'],
                         '-n', JOB_NAME, '-o', '%F').splitlines()
    require(all(job.strip().isdecimal() for job in rows), f'Unexpected squeue job IDs: {rows}')
    return {job.strip() for job in rows}


SUBMIT_FIELD = re.compile(r'MaxSubmit(?:Jobs)?(?:PU|PerUser)', re.IGNORECASE)


def submit_limit():
    # Read the header so the column name of this Slurm version is not assumed.
    lines = [r for r in ariel.command('sacctmgr', '-P', 'show', 'qos', 'where',
                                      'name='+ariel.QOS).splitlines() if r.strip()]
    require(len(lines) >= 2, f'Cannot read QoS {ariel.QOS}: {lines}')
    header = [h.strip() for h in lines[0].split('|')]
    rows = [r.split('|') for r in lines[1:] if r.split('|')[0].strip()==ariel.QOS]
    require(len(rows)==1, f'Cannot identify QoS {ariel.QOS}: {lines}')
    columns = [i for i,h in enumerate(header) if SUBMIT_FIELD.fullmatch(h)]
    if not columns:
        return None
    limit = rows[0][columns[0]].strip()
    if limit in ('', '-1', 'UNLIMITED', 'INFINITE'):
        return None
    require(limit.isdecimal(), f'Unexpected {header[columns[0]]}: {limit}')
    return int(limit)


def quota_slots():
    limit = submit_limit()
    if limit is None:
        return None
    queued = ariel.command('squeue', '-a', '-r', '-h', '-u', os.environ['USER'], '-o', '%q').splitlines()
    return max(0, limit - sum(q.strip()==ariel.QOS for q in queued))


def archive_inflight(reason):
    path = ariel.RUNS/'submit-in-flight.json'
    old = read(path)
    rejected = ariel.RUNS/PHASE/'rejected-submissions'/f"{old['ticket']}.json"
    record = {**old,'rejection_reason':reason}
    if rejected.exists():
        require(read(rejected)==record,f'Conflicting rejection record: {rejected}')
    else:
        write(rejected,record)
    path.unlink()


def verify_recovery(ticket):
    if ticket is None:
        return
    path = ariel.RUNS/'submit-in-flight.json'
    if not path.exists():
        return
    old = read(path)
    require(old['ticket']==ticket and old['phase']==PHASE, f'Pending receipt does not match {ticket}')
    require(not active_arrays(), 'An official array is active. Check its ID before recovering.')
    started = datetime.fromtimestamp(int(ticket)//1_000_000_000).strftime('%Y-%m-%dT%H:%M:%S')
    jobs = ariel.command('sacct', '-nP', '-X', '-u', os.environ['USER'], '-S', started,
                         '--format=JobID%64,JobName%64,State').splitlines()
    conflicts = [r for r in jobs if len(r.split('|'))>=2 and r.split('|')[1].strip()==JOB_NAME]
    require(not conflicts, f'Official allocation recorded after denied submission: {conflicts}')
    archive_inflight('Controller returned QOSMaxSubmitJobPerUserLimit in supplied terminal output.')
    print(stamp(),'RECOVERED_DENIED_SUBMISSION',ticket,flush=True)


def pending(plan):
    return [i for i,shard in enumerate(plan['shards']) if not ariel.valid(PHASE,i,shard)]


def submit_wave(indices, minutes):
    runs = ariel.RUNS
    ticket = str(time.time_ns())
    phase_dir = runs/PHASE
    logs = phase_dir/'slurm'
    logs.mkdir(parents=True,exist_ok=True)
    resources = ariel.resources()
    require(resources['max_wall_seconds'] is None or minutes*60 <= resources['max_wall_seconds'],
            'Requested walltime exceeds the current partition/QoS limit')
    quota = quota_slots()
    slots = min(4,resources['available_workers'],len(indices), quota if quota is not None else 4)
    if slots==0:
        print(stamp(),'WAITING_FOR_SLOTS',json.dumps({'gpu_slots':resources['available_workers'],'submission_slots':quota}),flush=True)
        return None
    common = ['--parsable','--job-name='+JOB_NAME,'--partition='+ariel.PARTITION,
               '--account='+ariel.ACCOUNT,'--qos='+ariel.QOS,'--chdir='+str(ariel.ROOT),
               '--nodes=1','--ntasks=1','--gres=gpu:normal:1','--cpus-per-task=4','--mem=40G',
               '--no-requeue',f'--time={minutes}',
               f'--output={logs}/%A_%a.out',f'--error={logs}/%A_%a.err']
    if resources['exclude']:
        common.append('--exclude='+','.join(resources['exclude']))
    job = [str(ariel.ROOT/'job.sh'),PHASE,ticket]
    print(ariel.command('sbatch','--test-only',*common,*job),flush=True)
    inflight = runs/'submit-in-flight.json'
    while slots:
        ticket = str(time.time_ns())
        job[-1] = ticket
        chosen = indices[:slots]
        options = common + [f"--array={','.join(map(str,chosen))}%{slots}"]
        write(inflight,dict(ticket=ticket,phase=PHASE,requested=chosen,submitted_options=options))
        attempt = subprocess.run(['sbatch',*options,*job],capture_output=True,text=True,timeout=60)
        if attempt.returncode and SUBMIT_DENIAL.search(attempt.stderr) and not attempt.stdout.strip():
            archive_inflight(attempt.stderr.strip())
            print(stamp(),'QOS_DENIED_WAVE',slots,attempt.stderr.strip(),flush=True)
            slots //= 2
            continue
        require(attempt.returncode==0, 'Unresolved sbatch response; preserve receipt: '+attempt.stderr.strip())
        job_id = attempt.stdout.strip().split(';')[0]
        require(job_id.isdecimal(),f'Unresolved sbatch output: {attempt.stdout!r}')
        receipt = dict(ticket=ticket,phase=PHASE,job_id=job_id,requested=chosen,workers=slots,
                       resource=resources,time_unix=time.time(),log=str(logs))
        write(phase_dir/'submissions'/f'{ticket}.json',receipt)
        inflight.unlink()
        print(stamp(),'SUBMITTED',JOB_NAME,job_id,PHASE,'workers',slots,'shards',chosen,'logs',logs,flush=True)
        return receipt
    raise ValueError('QoS rejected even a one-task array. Check other queued jobs and the QoS submit limit.')


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def wait_wave(wave, plan):
    job = wave['job_id']
    absent_since = None
    ids = {f'{job}_{index}' for index in wave['requested']}
    while True:
        if job not in active_arrays():
            result = ariel.accounting(job)
            rows = {r.split('|')[0]:r.split('|')[1:3] for r in result['rows']}
            if ids<=rows.keys() and all(rows[id][0] not in ('PENDING','RUNNING','COMPLETING','CONFIGURING') for id in ids):
                require(all(rows[id]==['COMPLETED','0:0'] for id in ids), f'Wave {job} failed: {result["rows"]}')
                # Files written on compute nodes can appear late on the login node's NAS view.
                deadline = time.monotonic()+RESULT_GRACE
                while True:
                    left = [i for i in wave['requested'] if not ariel.valid(PHASE,i,plan['shards'][i])]
                    if not left or time.monotonic()>=deadline:
                        break
                    for i in left:
                        try:
                            os.listdir(ariel.workdir(PHASE,i))
                        except FileNotFoundError:
                            pass
                    time.sleep(RESULT_POLL)
                require(not left,f'Wave {job} is missing validated results for shards {left}')
                done = sum(ariel.valid(PHASE,i,s) for i,s in enumerate(plan['shards']))
                print(stamp(),'WAVE_VERIFIED',job,len(ids),'shards_verified',done,'of',len(plan['shards']),flush=True)
                return
            absent_since = time.monotonic() if absent_since is None else absent_since
            require(time.monotonic()-absent_since<180,f'Accounting did not settle for {job}: {result}')
        time.sleep(INTERVAL)


def run(minutes, ticket):
    require(0<minutes<=6*24*60,'Use a valid walltime up to six days')
    ariel.check_source()
    require(read(ariel.WORK/'environment.json')['versions']==ariel.dependencies(),'Installed environment changed')
    require((ariel.RUNS/'smoke/verified.json').is_file(),'Official smoke verification is missing')
    with (ariel.RUNS/'full-wave-controller.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            with (ariel.WORK/'submit.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                verify_recovery(ticket)
                ticket = None
                require(not (ariel.RUNS/'submit-in-flight.json').exists(),'Unresolved submission receipt; inspect Slurm')
                plan = ariel.plan_shards(PHASE)
                active = active_arrays()
                known = {r['job_id']:r for r in ariel.submissions(PHASE)}
                if active:
                    require(len(active)==1 and active<=known.keys(),f'Unrecognized active official job(s): {active}')
                    wave = known[next(iter(active))]
                else:
                    left = pending(plan)
                    if not left:
                        break
                    wave = submit_wave(left,minutes)
            if wave is None:
                time.sleep(INTERVAL)
            else:
                wait_wave(wave,plan)
    ariel.verify(PHASE)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--minutes',type=int,default=30)
    p.add_argument('--recover-denied-ticket')
    args=p.parse_args()
    run(args.minutes,args.recover_denied_ticket)
