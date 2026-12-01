"""Interactive Seraph control for pilot, full cohort, status and verified export."""
import argparse
from collections import Counter
import fcntl
import getpass
from datetime import datetime, timedelta
import json
import math
import os
import re
import tarfile
import uuid
from zoneinfo import ZoneInfo

import experiment as exp
from experiment import HERE, LOGS, METHODS, STATE, need, read, sha, write
import control as resource

TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                   "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
R1_PILOT = "505167"
R1_MANIFEST_SHA = "4ebe3f39b16262bf09ed3b79cf756f5e750bd4189f20f8621a1f4025dab7b624"


def live(job):
    queue = resource.checked("squeue", "-h", "-r", "-u", getpass.getuser(), "-o", "%A|%i|%T|%R")
    return [line for line in queue.splitlines() if line.split("|", 1)[0] == job]


def archive_job(job):
    info, detail = exp.cast_full.accounting(job)
    need(info is not None, "Slurm accounting query failed: " + detail)
    return info, detail


def jobs(phase):
    return sorted((STATE / "jobs" / phase).glob("*.json"), key=lambda path: path.stat().st_mtime_ns)


def import_r1_pilot(plan):
    r1 = HERE.parent / "slake-decoding-r1"
    prior_state = r1 / "state"
    state_receipt = STATE / "r1-import.json"
    STATE.mkdir(exist_ok=True)
    # NFS requires a writable descriptor for an exclusive flock.
    with (STATE / "submit.lock").open("a") as lock, (prior_state / "submit.lock").open("r+") as old_lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fcntl.flock(old_lock, fcntl.LOCK_EX)
        need(not (prior_state / "sbatch-in-flight.json").exists()
             and {p.stem for p in (prior_state / "jobs" / "pilot").glob("*.json")} == {R1_PILOT}
             and not list((prior_state / "jobs" / "full").glob("*.json")),
             "Unexpected additional r1 submissions")
        need(not (STATE / "sbatch-in-flight.json").exists() and not live(R1_PILOT),
             "Wait for prior Slurm submissions to resolve")
        states, _ = archive_job(R1_PILOT)
        need(states.get(R1_PILOT + "_0") == ["FAILED", "1:0"], "Unexpected original pilot exit status")
        manifest = r1 / "SHA256SUMS"
        need(sha(manifest) == R1_MANIFEST_SHA, "Original source manifest changed")
        files = {rel: sha256 for sha256, rel in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
        prior = read(prior_state / "plan.json")
        source_plan = prior["sha256"]
        need(source_plan == exp.digest({k: v for k, v in prior.items() if k != "sha256"}),
             "Original pilot plan hash differs")
        comparable = set(plan) - {"sha256", "sources", "reuse"}
        need(all(prior[k] == plan[k] for k in comparable)
             and prior["sources"]["spatial"] == plan["sources"]["spatial"]
             and all(sha(r1 / rel) == files[rel] == expected
                     for rel, expected in prior["sources"]["comparison"].items())
             and files["decoders.py"] == plan["sources"]["comparison"]["decoders.py"],
             "Pilot cohort, settings, checkpoints, or VCD/DoLA execution code changed")
        ticket = read(prior_state / "jobs" / "pilot" / (R1_PILOT + ".json"))
        need(ticket["job"] == R1_PILOT and ticket["plan"] == source_plan and ticket["phase"] == "pilot"
             and ticket == read(LOGS / R1_PILOT / "submission.json"), "Original pilot ticket changed")
        case_dir = LOGS / R1_PILOT / "cases"
        completed = {(p.parent.name, p.stem) for p in case_dir.glob("*/*.json")}
        expected = {(m, sid) for m in ("VCD", "DoLA") for sid in plan["pilot_ids"]}
        need(len(expected) == 16 and completed == expected
             and expected <= {tuple(row) for assignment in ticket["assignments"] for row in assignment},
             "Original pilot does not contain exactly the expected 16 completed outputs")
        frozen = exp.old_plan()
        need(frozen["sha256"] == plan["spatial_plan"], "Frozen input plan changed")
        inputs = {sid: exp.digest(exp.validate_input(frozen["cases"][sid])[1]) for sid in plan["pilot_ids"]}
        model_source = exp.cast_run.inputs()["model_attention_source_sha256"]
        reused = {"VCD": {}, "DoLA": {}}
        for method, sid in sorted(expected):
            old_receipt = read(prior_state / "completed" / method / (sid + ".json"))
            artifact = case_dir / method / (sid + ".json")
            need(old_receipt == {"job": R1_PILOT, "plan": source_plan, "sha256": sha(artifact)},
                 "Original output receipt changed: " + str(artifact))
            result = exp.read_artifact(plan, method, sid, artifact, source_plan=source_plan)
            need(result["input_sha256"] == inputs[sid]
                 and result["environment"]["model_source_sha256"] == model_source,
                 "Original output input or model identity differs: " + str(artifact))
            reused[method][sid] = old_receipt["sha256"]
        exp.immutable(state_receipt, dict(plan=plan["sha256"], job=R1_PILOT, source_plan=source_plan,
                                          source_manifest_sha256=R1_MANIFEST_SHA, outputs=reused))
        for method, sid in sorted(expected):
            exp.immutable(exp.record_path(method, sid),
                          dict(job=R1_PILOT, plan=plan["sha256"], source_plan=source_plan,
                               sha256=reused[method][sid]))
        exp.immutable(STATE / "jobs" / "pilot" / (R1_PILOT + ".json"), ticket)
        print("SLAKE_R1_IMPORTED", R1_PILOT, "VCD=8", "DoLA=8", flush=True)


def archived_cast_count(plan, phase):
    checked = STATE / "pilot_verified.json"
    if phase == "full" and checked.is_file() and read(checked)["cast_parity"]:
        return len(plan["reuse"]["outputs"])
    return 0


def pending(plan, phase):
    pilot = phase == "pilot"
    ids = plan["pilot_ids"] if pilot else plan["case_ids"]
    reuse = archived_cast_count(plan, phase)
    methods = plan["methods"]
    if plan.get("protocol") == "cast_temporal":
        return [("CAST", sid) for sid in ids if exp.output(plan, "CAST", sid) is None]
    if plan.get("protocol") == "followup":
        from followup import planned
        return [(method, sid) for method, sid in planned(plan, phase) if exp.output(plan, method, sid) is None]
    if plan.get("protocol") == "paper_full":
        from paper_protocol import is_reused
        return [(method, sid) for method in methods for sid in ids
                if not is_reused(plan, method, sid) and exp.output(plan, method, sid) is None]
    return [(method, sid) for method in methods for sid in ids
            if not (method == "CAST" and reuse and sid in plan["reuse"]["outputs"])
            and exp.output(plan, method, sid) is None]


def positions(items, n):
    groups = {method: [row for row in items if row[0] == method] for method in METHODS}
    active = [method for method, rows in groups.items() if rows]
    assignments = []
    for worker in range(n):
        # Start different methods across workers so this run measures all throughputs early.
        shift = worker % len(active)
        order = active[shift:] + active[:shift]
        assignments.append([case for method in order for case in groups[method][worker::n]])
    return [rows for rows in assignments if rows]


def recover_outputs(plan, ticket):
    job = ticket["job"]
    for method, sid in (row for group in ticket["assignments"] for row in group):
        artifact = LOGS / job / "cases" / method / (sid + ".json")
        receipt = exp.record_path(method, sid)
        if artifact.is_file() and not receipt.exists():
            exp.read_artifact(plan, method, sid, artifact)
            exp.immutable(receipt, dict(job=job, plan=plan["sha256"], sha256=sha(artifact)))
            print("SLAKE_RECOVERED_OUTPUT", job, method, sid)


def submit(plan, phase):
    if plan.get("protocol") == "paper_full":
        from paper_protocol import check_previous_full
        check_previous_full()
    STATE.mkdir(exist_ok=True)
    with (STATE / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        need(not (STATE / "sbatch-in-flight.json").exists(),
             "An sbatch receipt is unresolved. Run recover before resubmitting.")
        if not plan.get("protocol"):
            need((STATE / "r1-import.json").is_file(), "Run import-r1 to verify and reuse Job 505167 first")
        for stage in ("pilot", "full"):
            for path in jobs(stage)[-1:]:
                job = path.stem
                if live(job):
                    print("SLAKE_ACTIVE", stage, job, "Use status before submitting again.")
                    return
                terminal, _ = archive_job(job)
                expected_tasks = len(read(path)["assignments"])
                need(all(terminal.get(f"{job}_{i}", [""])[0].split(" ")[0] in TERMINAL_STATES
                         for i in range(expected_tasks)), "Previous job terminal states are still unconfirmed")
                recover_outputs(plan, read(path))
        if phase == "full":
            receipt = read(STATE / "pilot_verified.json")
            need(receipt["plan"] == plan["sha256"] and
                 sha(LOGS / receipt["job"] / "report.json") == receipt["report_sha256"],
                 "Run verify pilot before submitting the full cohort")
        items = pending(plan, phase)
        if not items:
            print("SLAKE_NO_PENDING", phase, "Run verify.")
            return
        default = 1 if phase == "pilot" else 4
        if plan.get("protocol") == "followup" and phase == "full":
            default = 2
        options, slots = resource.ariel_options(with_slots=True)
        assignments = positions(items, min(default, slots, len(items)))
        workers = len(assignments)
        pilot_wall = "01:30:00"
        # Use shorter retryable allocations if the account limit rejects the proposed walltime.
        full_wall = os.environ.get("SLAKE_WALLTIME", "01:30:00" if plan.get("protocol") == "followup" else "04:00:00")
        wall = pilot_wall if phase == "pilot" else full_wall
        need(re.fullmatch(r"\d{2}:\d{2}:\d{2}", wall), "Use HH:MM:SS for SLAKE_WALLTIME")
        launch_id = uuid.uuid4().hex
        launch = dict(phase=phase, launch=launch_id, plan=plan["sha256"],
                      assignments=assignments)
        write(STATE / "launches" / (launch_id + ".json"), launch)
        LOGS.mkdir(exist_ok=True)
        python = resource.discover_python()
        options += ["--parsable", "--job-name=slake-decoding-" + launch_id[:10],
                    "--nodes=1", "--ntasks=1", "--gres=gpu:normal:1", "--cpus-per-task=8",
                    "--mem=32G", "--time=" + wall, "--chdir=" + str(HERE),
                    "--array=" + f"0-{workers-1}%{workers}",
                    "--output=" + str(LOGS / "%A_%a.out"), "--error=" + str(LOGS / "%A_%a.err")]
        args = [*options, str(HERE / "job.sh"), python, launch_id]
        print(resource.checked("sbatch", "--test-only", *args), flush=True)
        write(STATE / "sbatch-in-flight.json", launch)
        result = resource.command("sbatch", *args)
        if result.returncode != 0:
            raise RuntimeError("sbatch returned an error. Use recover to verify acceptance before retry: "
                               + result.stderr.strip())
        job = result.stdout.strip().split(";")[0]
        need(re.fullmatch(r"\d+", job), "Invalid sbatch response. Use recover.")
        record_job(launch, job)
        print("SLAKE_JOB_ID", job, "phase", phase, "GPU", workers, "pending", len(items), flush=True)
        print("RESULTS", LOGS / job, "LOGS", LOGS / f"{job}_%a.out", LOGS / f"{job}_%a.err")


def record_job(launch, job):
    phase = launch["phase"]
    ticket = {**launch, "job": job}
    exp.immutable(STATE / "jobs" / phase / (job + ".json"), ticket)
    exp.immutable(LOGS / job / "submission.json", ticket)
    (STATE / "sbatch-in-flight.json").unlink()


def recover():
    with (STATE / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch = read(STATE / "sbatch-in-flight.json")
        name = "slake-decoding-" + launch["launch"][:10]
        start = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S")
        records = resource.checked("sacct", "-nP", "-X", "-S", start, "--name=" + name,
                                   "--format=JobIDRaw,JobName%80")
        queue = resource.checked("squeue", "-h", "-r", "--name=" + name, "-o", "%A|%j")
        matches = {job.split("_")[0] for line in (records + "\n" + queue).splitlines()
                   for job, candidate in [line.strip().split("|")] if candidate == name}
        need(len(matches) <= 1 and all(re.fullmatch(r"\d+", job) for job in matches),
             "Ambiguous Slurm receipt: " + repr(matches))
        if matches:
            record_job(launch, matches.pop())
            print("SLAKE_RECOVERED", name)
        else:
            age = datetime.now().timestamp() - (STATE / "sbatch-in-flight.json").stat().st_mtime
            need(age >= 120, "Allow two minutes for Slurm accounting, then run recover again")
            (STATE / "sbatch-in-flight.json").unlink()
            print("SLAKE_NO_ACCEPTED_SUBMISSION", name)


def local_end(log, count=8):
    if log.is_file():
        return resource.checked("tail", "-n", str(count), str(log))


def status(plan, phase):
    paths = jobs(phase)
    need(bool(paths), f"No {phase} submission recorded")
    ticket = read(paths[-1])
    job = ticket["job"]
    p = LOGS / job
    queue = live(job)
    records, detail = archive_job(job)
    if detail:
        print(detail)
    for line in queue:
        print(line)
    measures, fail, new_done, pending_tasks, eta, new_seconds = {}, 0, 0, [], [], 0.0
    for task, assigned in enumerate(ticket["assignments"]):
        path = p / "workers" / f"{task}.json"
        progress = read(path) if path.is_file() else {}
        counts = progress.get("completed", {})
        durations = progress.get("durations", {})
        measures[task] = (counts, durations)
        new_done += sum(counts.values())
        new_seconds += sum(durations.values())
        fail += progress.get("failed", 0)
        pending_tasks.append((task, Counter(m for m, _ in assigned) - Counter(counts)))
        print("TASK", task, records.get(f"{job}_{task}", ["UNCONFIRMED"]), progress.get("status", "NO_WORKER"),
              "COMPLETED", sum(counts.values()), "/", len(assigned), "ACTIVE", progress.get("active"))
        for ext in ("out", "err"):
            tail = local_end(LOGS / f"{job}_{task}.{ext}")
            if tail:
                print(f"{job}_{task}.{ext}\n{tail}")
    ids = plan["pilot_ids"] if phase == "pilot" else plan["case_ids"]
    expected = len(ids) * len(plan["methods"])
    remaining = len(pending(plan, phase))
    if plan.get("protocol") == "followup":
        from followup import planned
        fresh = len(planned(plan, phase))
        print("TARGET_OUTPUTS", fresh - remaining, "/", fresh, "REUSED_506729", expected - fresh)
    failed_workers = sum(records.get(f"{job}_{task}", [""])[0].startswith(
        ("CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"))
        for task, _ in pending_tasks)
    print("JOB", job, "COMPLETE", expected - remaining, "/", expected, "MISSING", remaining,
          "FAILED_CASES_THIS_JOB", fail, "FAILED_WORKERS_THIS_JOB", failed_workers,
          "REUSED_CAST", archived_cast_count(plan, phase))
    if plan.get("protocol") == "paper_full":
        from paper_protocol import REUSED
        count = len(set(ids) & set(plan["reused_ids"]))
        print("REUSED_505598", count * len(REUSED), "REUSED_506523", count * (len(plan["methods"]) - len(REUSED)))
    if plan.get("protocol") == "cast_temporal":
        print("REUSED_506573", len(ids) * (len(plan["methods"]) - 1))
    if new_seconds:
        print("NEW_OUTPUTS", new_done, "MEASURED_OUTPUTS_PER_WORKER_SECOND", round(new_done / new_seconds, 5))
    if remaining == 0:
        print("ETA_HHMMSS 00:00:00")
        return
    if not queue:
        print("ETA_UNAVAILABLE", "job ended with missing outputs")
        return
    if any("|PENDING|" in item for item in queue):
        print("ETA_UNAVAILABLE", "one or more workers are queued")
        return
    for task, remaining_methods in pending_tasks:
        estimate = 0.0
        for method, count in remaining_methods.items():
            own_n, own_sec = measures[task][0].get(method, 0), measures[task][1].get(method, 0)
            n = own_n or sum(pair[0].get(method, 0) for pair in measures.values())
            secs = own_sec if own_n else sum(pair[1].get(method, 0) for pair in measures.values())
            if not n or not secs:
                print("ETA_UNAVAILABLE", "no measured throughput in this job for", method)
                return
            estimate += count * secs / n
        eta.append(estimate)
    sec = math.ceil(max(eta))
    hours, remainder = divmod(sec, 3600)
    minutes, seconds = divmod(remainder, 60)
    finish = datetime.now(ZoneInfo("Asia/Seoul")) + timedelta(seconds=sec)
    print(f"ETA_HHMMSS {hours:02d}:{minutes:02d}:{seconds:02d} FINISH_KST {finish.isoformat(timespec='seconds')}")


def verify(plan, phase):
    paths = jobs(phase)
    need(bool(paths), f"No {phase} submission recorded")
    job = paths[-1].stem
    p = LOGS / job
    if phase == "full":
        paths = jobs("pilot") + paths
    attempts, historical_failures, failed_workers = [], 0, 0
    seen = set()
    duplicate = []
    unexpected = []
    for path in paths:
        old_job = path.stem
        need(not live(old_job), "Slurm job is still active: " + old_job)
        ticket = read(path)
        states, detail = archive_job(old_job)
        entries = [(m, sid) for group in ticket["assignments"] for m, sid in group]
        allowed = set(entries)
        need(len(allowed) == len(entries), "Duplicate launch assignment")
        # Older timed-out attempts may supply independently verified output receipts.
        for task in range(len(ticket["assignments"])):
            record = states.get(f"{old_job}_{task}")
            need(record is not None and record[0].split(" ")[0] in TERMINAL_STATES,
                 "Slurm accounting still lacks a terminal task: " + f"{old_job}_{task}")
            worker_path = LOGS / old_job / "workers" / f"{task}.json"
            worker = read(worker_path) if worker_path.is_file() else {}
            historical_failures += worker.get("failed", 0)
            failed_workers += int(record != ["COMPLETED", "0:0"])
        recover_outputs(plan, ticket)
        for file in (LOGS / old_job / "cases").glob("*/*.json"):
            key = file.parent.name, file.stem
            if key in seen:
                duplicate.append([old_job, *key])
            seen.add(key)
            if key not in allowed:
                unexpected.append([old_job, *key])
        attempts.append(dict(job=old_job, phase=ticket["phase"], accounting=detail))
    need(not duplicate and not unexpected, "Duplicate or unassigned raw outputs: " + repr([duplicate, unexpected]))
    methods = list(plan["methods"])
    protocol = plan.get("protocol")
    if protocol == "cast_temporal":
        from cast_temporal import score as score_protocol, render as render_protocol
    elif protocol == "paper_full":
        from paper_protocol import score as score_protocol, render as render_protocol
    elif protocol == "appendix":
        from appendix_protocol import score as score_protocol, render as render_protocol
    elif protocol == "followup":
        from followup import score as score_protocol, render as render_protocol
    elif protocol == "arcd_fa2":
        from arcd_fa2 import score as score_protocol, render as render_protocol
    if protocol:
        coverage, paired, outputs, mismatches = score_protocol(plan, phase)
        scores = exp.aggregate(paired, methods, reference_field=None if protocol == "cast_temporal" else "reference")
    else:
        coverage, paired, outputs, mismatches = exp.score(plan, phase)
        scores = exp.aggregate(paired)
    coverage.update(failed=0, historical_failed_attempts=historical_failures,
                    historical_failed_workers=failed_workers)
    report = dict(status="SLAKE_VERIFIED", job=job, phase=phase, plan=plan["sha256"],
                  cohort=coverage, conditions=plan["methods"], eos=plan["eos"], cap=plan["cap"],
                  fixture=plan["fixture"], spatial_plan=plan["spatial_plan"], parent=plan["parent"],
                  sources=plan["sources"], checkpoints=plan["checkpoints"],
                  cast_reuse={k: v for k, v in plan["reuse"].items() if k != "outputs"},
                  attempts=attempts, scores=scores, bootstrap=dict(replicates=10000, seed=20261127,
                                                                                unit="image_sha256"))
    report["environments"] = {
        method: [json.loads(value) for value in sorted(
            {json.dumps(r["environment"], sort_keys=True) for r in outputs
             if r["method"] == method and "environment" in r})]
        for method in methods}
    if protocol:
        report.update(protocol=protocol, reference=plan["reference"], sample=plan["sample"],
                      parameter_notes=plan["parameter_notes"])
    if protocol == "followup":
        from followup import report_details
        report_details(report, paired, outputs, plan)
    if protocol == "arcd_fa2":
        from arcd_fa2 import report_details
        report_details(report, paired, outputs, plan)
    if protocol == "paper_full":
        report["appendix_reference"] = plan["appendix_reference"]
        report["reused_ids"] = plan["reused_ids"]
        report["subset_reference"] = plan["subset_reference"]
    if protocol == "cast_temporal":
        report["cast_off_reference"] = plan["cast_off_reference"]
        report["cast_on_minus_off"] = exp.aggregate(paired, ["CAST"], reference_field="reference")
    if (STATE / "r1-import.json").is_file():
        prior = read(STATE / "r1-import.json")
        report["prior_pilot_reuse"] = {k: prior[k] for k in ("job", "source_plan", "source_manifest_sha256")}
        report["prior_pilot_reuse"]["counts"] = {m: len(rows) for m, rows in prior["outputs"].items()}
    opera = [row["evidence"] for row in outputs if row["method"] == "OPERA"]
    if opera:
        report["opera_gpu_memory"] = {
            "peak_allocated_bytes": max(e["cuda_peak_allocated_bytes"] for e in opera),
            "peak_reserved_bytes": max(e["cuda_peak_reserved_bytes"] for e in opera),
        }
    if phase == "full" and coverage["reused_cast"]:
        pilot_receipt = read(STATE / "pilot_verified.json")
        report["environments"]["CAST"] = read(LOGS / pilot_receipt["job"] / "report.json")["environments"]["CAST"]
        report["cast_reuse"]["execution_workers"] = read(LOGS / exp.CAST_JOB / "report.json")["workers"]
    if phase == "pilot":
        report["cast_pilot_archive_mismatches"] = mismatches
        report["cast_archive_eligible"] = bool(plan["reuse"]["outputs"]) and not mismatches
    write(p / "paired-scores.json", paired)
    write(p / "outputs.json", outputs)
    report["files"] = {k: sha(p / k) for k in ("paired-scores.json", "outputs.json")}
    write(p / "report.json", report)
    table = render_protocol(report) if protocol else render_table(report)
    (p / "table.md").write_text(table)
    if phase == "pilot":
        exp.immutable(STATE / "pilot_verified.json", dict(plan=plan["sha256"], job=job,
                                                         report_sha256=sha(p / "report.json"),
                                                         cast_parity=report["cast_archive_eligible"]))
    print("SLAKE_VERIFIED", phase, job, coverage)
    if opera:
        peak = report["opera_gpu_memory"]
        print(f'OPERA_GPU_PEAK_MIB allocated={peak["peak_allocated_bytes"] / (1 << 20):.1f}'
              f' reserved={peak["peak_reserved_bytes"] / (1 << 20):.1f}')
    print(table)


def render_table(report):
    lines = ["| 방법 | CLOSED | Δ CLOSED %p [95% CI] | OPEN | Δ OPEN %p [95% CI] | 실제 dtype / backend | CAST 재사용 |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for method in METHODS:
        cells = [method]
        for typ in exp.COHORT:
            metrics = report["scores"][typ]
            cells.append(f'{metrics["scores"][method]:.2f}')
            d = metrics["baseline_minus_cast"].get(method)
            cells.append("기준" if d is None else
                         f'{d["delta_pp"]:+.2f} [{d["ci95_pp"][0]:+.2f}, {d["ci95_pp"][1]:+.2f}]')
        settings = report["conditions"][method]
        cells += [settings["dtype"] + " / " + settings["backend"],
                  str(report["cohort"]["reused_cast"]) if method == "CAST" else "—"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def pack(job):
    need(re.fullmatch(r"\d+", job), "Invalid job ID")
    p = LOGS / job
    report = read(p / "report.json")
    need(report["status"] == "SLAKE_VERIFIED" and report["job"] == job, "Run verify before pack")
    exports = {f: p / f for f in ("report.json", "paired-scores.json", "outputs.json", "table.md")}
    for attempt in report["attempts"]:
        ref = attempt["job"]
        for log in LOGS.glob(f"{ref}_*"):
            if log.suffix in (".out", ".err"):
                exports["logs/" + log.name] = log
    filename = f"slake-decoding-{job}.tar.gz"
    prefix = p / (filename + ".tmp")
    manifest = p / "SHA256SUMS"
    manifest.write_text("".join(f"{sha(path)}  {name}\n" for name, path in sorted(exports.items())))
    with tarfile.open(prefix, "w:gz") as archive:
        archive.add(manifest, arcname=manifest.name, recursive=False)
        for name, path in exports.items():
            archive.add(path, arcname=name, recursive=False)
    os.replace(prefix, p / filename)
    (p / (filename + ".sha256")).write_text(f"{sha(p / filename)}  {filename}\n")
    print("SLAKE_ARCHIVE", p / filename, p / (filename + ".sha256"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inspect", "prepare", "import-r1", "pilot", "full", "status", "verify", "pack",
                                            "recover", "worker"))
    parser.add_argument("argument", nargs="?")
    args = parser.parse_args()
    command = args.command
    if command == "inspect":
        print("EXPECTED_PYTHON", resource.discover_python(), flush=True)
        print("CURRENT_PARTITION_QOS", resource.ariel_options(with_slots=True))
        print(resource.checked("sinfo", "-N", "-p", resource.PARTITION, "-o", "%N %t %G %E"))
        for node in sorted(resource.ALLOWED_NODES):
            detail = resource.checked("scontrol", "-o", "show", "node", node)
            print(node, *re.findall(r"(?:CfgTRES|AllocTRES|GresUsed)=[^ ]+", detail))
        print(resource.checked("sacctmgr", "-nP", "show", "qos", "where", "name=" + resource.QOS,
                               "format=Name,MaxWall,MaxTRESPU"))
    elif command == "prepare":
        if (HERE / "arcd_fa2_reference.json").is_file():
            from arcd_fa2 import prepare
            prepare()
        elif (HERE / "followup_reference.json").is_file():
            from followup import prepare
            prepare()
        elif (HERE / "cast_temporal_sources.json").is_file():
            from cast_temporal import prepare
            prepare()
        elif (HERE / "paper_subset.json").is_file():
            from paper_protocol import prepare
            prepare()
        elif (HERE / "appendix_subset.json").is_file():
            from appendix_protocol import prepare
            prepare()
        else:
            exp.prepare()
    elif command == "recover":
        recover()
    elif command == "worker":
        exp.worker(args.argument)
    elif command == "pack":
        pack(args.argument or "")
    else:
        plan = exp.load_plan()
        if command == "import-r1":
            import_r1_pilot(plan)
        elif command in ("pilot", "full"):
            submit(plan, command)
        else:
            need(args.argument in ("pilot", "full"), "Specify pilot or full")
            (status if command == "status" else verify)(plan, args.argument)


if __name__ == "__main__":
    main()
