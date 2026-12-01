"""Run and score the fixed SLAKE corpus with the verified batched Spatial operator."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import socket
import time
import uuid
from zoneinfo import ZoneInfo

import control
import run as pilot
from common import digest, immutable, metric, need, read, sha, write

HERE = pilot.HERE
LOGS = pilot.LOGS
STATE = HERE / "state"
FIXTURE = pilot.ARIEL_REBUILD / "results/step80-comparison-inputs/fixture"
STEP80 = pilot.ARIEL_REBUILD / "results/step80-comparison-full"
STEP84 = pilot.ARIEL_REBUILD / "results/step84-b2-full"
PILOT = HERE.parent / "cast-spatial-seraph-sbatch-ariel-r2"
PILOT_JOB = "504921"
STEP80_SHA = "e73250456c8de9cd37dba05ce67ff3e70ea8761d706de23344bf950c773b6818"
STEP84_SHA = "bc84e98480f9ad29308e73c0fc50c964720aa96b115b03f9212528321ad1905c"
PAIRED_SHA = "68d97340ec368caefefd92c53ffa548d9767926d8f15f225110b3f60c1af93e2"
REFERENCE = "Draft__bias__OFF"
CELLS = ("visual", "public_prompt")
CAP = 256
COHORT = {"CLOSED": 416, "OPEN": 645}
LABELS = "private_evaluation_and_GT_selection.json"


def plan_body(path, key, expected=None):
    obj = read(path)
    actual = obj.pop(key)
    need(actual == digest(obj) and (expected is None or actual == expected),
         "Plan or manifest mismatch: " + str(path))
    return obj


def sources():
    return {str(path.relative_to(HERE)): sha(path) for path in
            (HERE / "full.py", HERE / "job.sh", HERE / "run.py", HERE / "runtime_env.sh",
             HERE / "spatial.py", HERE / "control.py", HERE / "selftest.py",
             HERE / "bundle/source/common.py")}


def accounting(job):
    result = control.command("sacct", "-n", "-P", "--jobs=" + job,
                             "--format=JobID%60,State%40,ExitCode,Elapsed")
    if result.returncode != 0:
        return None, result.stderr.strip()
    rows = {}
    for line in result.stdout.splitlines():
        key, state, exit_code, _ = (word.strip() for word in line.split("|"))
        rows[key] = [state, exit_code]
    return rows, result.stdout.strip()


def old_result(ref_report, case_id):
    rel = f"samples/{case_id}/{REFERENCE}.json"
    path = STEP80 / rel
    need(sha(path) == ref_report["evidence_sha256"][rel], "STEP80 output hash differs: " + case_id)
    row = read(path)
    need(row["sample_id"] == case_id and row["plan_sha256"] == STEP80_SHA and
         row["cell"] == REFERENCE, "STEP80 output identity differs: " + case_id)
    return row


def first_difference(left, right):
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        if a != b:
            return {"token_number": index + 1, "left_token_id": a, "right_token_id": b}
    return None


def diagnose(pilot_inputs, step80_report):
    out = PILOT / "runs" / PILOT_JOB
    state = read(out / "progress.json")
    need(state["completed"] == 8 and state["status"] == "GPU_PASS" and
         sha(out / "report.json") == state["report_sha256"], "GPU canary receipt differs")
    report = read(out / "report.json")
    accounted, _ = accounting(PILOT_JOB)
    need(accounted is not None and accounted.get(PILOT_JOB) == ["COMPLETED", "0:0"],
         "Job 504921 completion is not verified by Slurm")
    names = {e["case"]["id"] + ".json" for e in pilot_inputs["cases"]}
    need(report["job_id"] == PILOT_JOB and report["manifest_sha256"] == pilot.DATA_SHA and
         report["outputs"] == 40 and set(report["files"]) == names and
         report["sources"] == state["sources"], "Canary manifest or inventory differs")
    need(all(sha(PILOT / path) == value for path, value in report["sources"].items()),
         "Job 504921 source hashes changed")
    rows = {}
    for entry in pilot_inputs["cases"]:
        sid = entry["case"]["id"]
        filename = sid + ".json"
        need(sha(out / filename) == report["files"][filename], "Canary bytes changed: " + sid)
        row = read(out / filename)
        old = old_result(step80_report, sid)
        old_prefix = old["generated_ids"][:16]
        newer = {key: item["generated_ids"] for key, item in row["results"].items()}
        need(old_prefix == row["historical_prefixes"]["STEP80"] == entry["STEP80_prefix"],
             "STEP80 canary reference differs: " + sid)
        rows[sid] = {
            "visual_vs_step80": first_difference(newer["visual"], old_prefix),
            "split_vs_native": first_difference(newer["split"], newer["native"]),
            "augmented_neutral_vs_split": first_difference(newer["augmented_neutral"], newer["split"]),
            "public_prompt_vs_visual": first_difference(newer["public_prompt"], newer["visual"]),
            "visual_vs_augmented_neutral": first_difference(newer["visual"], newer["augmented_neutral"]),
            "prefix_tokens": {**newer, "step80": old_prefix},
        }
    need(sum(row["visual_vs_step80"] is not None for row in rows.values()) == 2,
         "Pilot mismatch tally differs from verified report")
    diagnosis = LOGS / PILOT_JOB / "spatial-prefix-diagnosis.json"
    immutable(diagnosis, {"pilot_job": PILOT_JOB, "pilot_report_sha256": sha(out / "report.json"),
                          "cases": rows})
    print("PREFIX_DIAGNOSIS", diagnosis, flush=True)
    for sid, row in rows.items():
        if row["visual_vs_step80"] is not None:
            print(sid, "VISUAL_VS_STEP80", row["visual_vs_step80"],
                  "SPLIT_VS_NATIVE", row["split_vs_native"], flush=True)
    return rows


def prepare():
    pilot_inputs = pilot.inputs()
    old = plan_body(STEP80 / "plan.json", "plan_sha256", STEP80_SHA)
    b2 = plan_body(STEP84 / "plan.json", "plan_sha256", STEP84_SHA)
    fixture = plan_body(FIXTURE / "fixture_manifest.json", "fixture_sha256", old["fixture_sha256"])
    need(old["fixture_sha256"] == b2["fixture_sha256"] and old["max_new_tokens"] == CAP and
         old["evaluation_eos"] == 32000 and old["cfg_scale"] == 1.5 and
         old["model_attention_source_sha256"] == pilot_inputs["model_attention_source_sha256"],
         "Full settings differ from the verified generations")
    ref_report = read(STEP80 / "verified_report.json")
    need(ref_report["plan_sha256"] == STEP80_SHA and ref_report["status"] == "FULL_COMPARISON_VERIFIED",
         "STEP80 report is not verified")
    need(sha(STEP80 / "paired_case_metrics.json") == PAIRED_SHA == ref_report["paired_case_metrics_sha256"],
         "STEP80 paired scores changed")
    pilot_rows = diagnose(pilot_inputs, ref_report)

    model_name = "microsoft__Phi-3.5-vision-instruct"
    config = pilot.ARIEL_REBUILD / "models" / model_name / "config.json"
    need(sha(config) == pilot_inputs["checkpoint_assets"][model_name]["config.json"]["sha256"],
         "Pinned Phi configuration changed")
    settings = read(config)
    short_limit = settings["original_max_position_embeddings"]
    cases = {}
    max_prefix = 0
    for case in old["cases"]:
        sid = case["id"]
        need(sid not in cases and re.fullmatch(r"slake-en-test-\d{4}", sid), "Unexpected case ID " + sid)
        image = FIXTURE / case["portable_image"]
        need(sha(image) == case["image_sha256"], "Image bytes changed: " + sid)
        proofs = {}
        for name in ("Draft_roi.npy", "Draft_inputs.json"):
            rel = f"samples/{sid}/{name}"
            proofs[name] = b2["frozen_inputs"][rel]
            need(sha(STEP80 / rel) == proofs[name], "Draft asset changed: " + sid + "/" + name)
        evidence = read(STEP80 / f"samples/{sid}/Draft_inputs.json")
        need(evidence["sample_id"] == sid and evidence["image_sha256"] == case["image_sha256"] and
             evidence["roi_file_sha256"] == proofs["Draft_roi.npy"] and
             not evidence["gt_answer_passed_to_processor"] and not evidence["GT_bbox_or_object_channels_passed"],
             "Unexpected processed inputs: " + sid)
        max_prefix = max(max_prefix, evidence["prefix_length"])
        cases[sid] = {"case": {key: case[key] for key in
                                ("id", "image_sha256", "portable_image", "question", "answer_type",
                                 "existing_input_identity")},
                      "proofs": proofs}
    need(max_prefix + CAP - 1 <= short_limit, "Full-corpus position length crosses the validated short RoPE regime")
    need(all(sum(row["case"]["answer_type"] == typ for row in cases.values()) == count
             for typ, count in COHORT.items()) and len(cases) == sum(COHORT.values()),
         "Full SLAKE cohort coverage differs")
    plan = {"cases": cases, "sources": sources(), "pilot_cases": sorted(pilot_rows),
            "pilot_prefixes": {sid: pilot_rows[sid]["prefix_tokens"] for sid in pilot_rows},
            "step80_plan": STEP80_SHA, "step84_plan": STEP84_SHA, "input_manifest": old["fixture_sha256"],
            "labels_sha256": fixture["files"][LABELS], "cells": list(CELLS), "max_new_tokens": CAP,
            "max_prefix_length": max_prefix, "short_limit": short_limit}
    plan["sha256"] = digest(plan)
    immutable(STATE / "plan.json", plan)
    print("CAST_FULL_PREPARED", plan["sha256"], len(cases), "max_prefix", max_prefix)


def load_plan():
    path = STATE / "plan.json"
    plan = plan_body(path, "sha256")
    need(plan["sources"] == sources(), "Full run sources changed after preparation")
    return {**plan, "sha256": digest(plan)}


def done(plan, sid, deep=False):
    receipt = STATE / "completed" / (sid + ".json")
    if not receipt.is_file():
        return None
    info = read(receipt)
    need(info["sample_id"] == sid and info["plan"] == plan["sha256"] and
         re.fullmatch(r"\d+", info["job_id"]), "Invalid sample receipt: " + sid)
    path = LOGS / info["job_id"] / "cases" / (sid + ".json")
    need(path.is_file(), "Completed artifact missing: " + sid)
    if deep:
        need(sha(path) == info["sha256"], "Completed artifact changed: " + sid)
    return path


def evaluate_case(entry, loaded):
    import numpy as np
    from spatial import spatial_generate

    model, layers, processor, runtime, api, _ = loaded
    case = entry["case"]
    sid = case["id"]
    base = STEP80 / "samples" / sid
    roi_path = base / "Draft_roi.npy"
    input_path = base / "Draft_inputs.json"
    need(sha(FIXTURE / case["portable_image"]) == case["image_sha256"] and
         all(sha(base / name) == expected for name, expected in entry["proofs"].items()),
         "Input changed after preparation: " + sid)
    data = runtime.base.inputs(processor, api, case, np.load(roi_path, allow_pickle=False), roi_path)
    need(digest(data.evidence) == digest(read(input_path)), "Processed input differs from STEP80: " + sid)
    rows = {}
    for condition in CELLS:
        print("CAST_FULL_CASE", sid, condition, flush=True)
        result = spatial_generate(model, layers, api, data, runtime.base, runtime, condition, CAP)
        ids = result["generated_ids"]
        rows[condition] = {
            "ids": ids, "prediction": processor.batch_decode([ids], skip_special_tokens=True)[0].strip().strip("."),
            "rope_factors": result["first_layer_rope"]["factors"], "fa2_calls": result["FA2"]["kernel_calls"],
            "attention_reference": result["FA2"]["first_layer_attention_reference"],
        }
    return rows


def worker(launch_name):
    need(re.fullmatch(r"[0-9a-f]{32}", launch_name or ""), "Invalid launch identifier")
    launch = read(STATE / "launches" / (launch_name + ".json"))
    plan = load_plan()
    need(launch["plan"] == plan["sha256"], "Launch plan changed")
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    need(re.fullmatch(r"\d+", job) and 0 <= index < launch["workers"], "Invalid Slurm array identifiers")
    path = LOGS / job / "workers" / f"{index}.json"
    assigned = launch["pending"][index::launch["workers"]]
    report = {"job_id": job, "task": index, "host": socket.gethostname(), "status": "LOADING",
              "plan": plan["sha256"], "assigned": len(assigned), "completed": 0, "failed": 0}
    write(path, report)
    case_id = None
    try:
        data = pilot.inputs()
        paths = pilot.checkpoint_paths(data, None, None)
        need(all(path is not None for path, _ in paths), "Pinned model or adapter not found on NAS")
        torch, env = pilot.environment()
        loaded = pilot.load_model(data, paths, torch, FIXTURE)
        report.update(status="RUNNING", started_unix=time.time(), environment=env,
                      model_source_sha256=loaded[-1], dtype="bfloat16", backend="flash_attention_2")
        write(path, report)
        for case_id in assigned:
            need(done(plan, case_id) is None, "Case already written by another worker: " + case_id)
            rows = evaluate_case(plan["cases"][case_id], loaded)
            result = LOGS / job / "cases" / (case_id + ".json")
            write(result, {"sample_id": case_id, "plan": plan["sha256"], "max_new_tokens": CAP, "rows": rows})
            immutable(STATE / "completed" / (case_id + ".json"),
                      {"sample_id": case_id, "plan": plan["sha256"], "job_id": job, "sha256": sha(result)})
            report["completed"] += 1
            write(path, report)
            case_id = None
        report.update(status="GPU_PASS", finished_unix=time.time())
        write(path, report)
        print("CAST_FULL_WORKER_PASS", index, report["completed"], flush=True)
    except BaseException as error:
        report.update(status="FAILED", failed=int(case_id is not None), case=case_id,
                      error=repr(error), finished_unix=time.time())
        write(path, report)
        raise


def ticket_path(phase):
    return STATE / (phase + "-submission.json")


def stage_ids(plan, phase):
    return plan["pilot_cases"] if phase == "pilot" else sorted(plan["cases"])


def submit(phase):
    plan = load_plan()
    if phase == "full":
        receipt = read(STATE / "pilot-pass.json")
        need(receipt["plan"] == plan["sha256"] and receipt["questions"] == 8,
             "The 256-token GPU canaries need verification first")
    path = ticket_path(phase)
    LOGS.mkdir(exist_ok=True)
    with (STATE / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("pilot", "full"):
            other = ticket_path(name)
            if other.is_file():
                prior = read(other)
                need(prior.get("job_id") or prior.get("status") == "REJECTED",
                     "A previous sbatch response is unresolved; inspect Slurm before submitting")

        ids = stage_ids(plan, phase)
        pending = [sid for sid in ids if done(plan, sid, deep=True) is None]
        if not pending:
            print("CAST_FULL_ALREADY_MEASURED", phase, len(ids), "run verify-" + phase)
            return
        options, slots = control.ariel_options(with_slots=True)
        workers = 1 if phase == "pilot" else min(4, slots, len(pending))
        python = control.discover_python()
        launch_name = uuid.uuid4().hex
        launch = {"phase": phase, "workers": workers, "pending": pending, "plan": plan["sha256"],
                  "reused": len(ids) - len(pending)}
        write(STATE / "launches" / (launch_name + ".json"), launch)
        argv = ["--parsable", "--job-name=" + control.JOB_NAME, "--nodes=1", "--ntasks=1",
                "--array=0-" + str(workers - 1) + "%" + str(workers), "--gres=gpu:normal:1",
                "--cpus-per-task=8", "--mem=32G", "--time=" + ("01:00:00" if phase == "pilot" else "2-00:00:00"),
                "--chdir=" + str(HERE), "--output=" + str(LOGS / "%A_%a.out"),
                "--error=" + str(LOGS / "%A_%a.err"), *options, str(HERE / "job.sh"), python, launch_name]
        print(control.checked("sbatch", "--test-only", *argv), flush=True)
        ticket = {**launch, "job_id": None, "launch": launch_name, "argv": argv}
        write(path, ticket)
        result = control.command("sbatch", *argv)
        if result.returncode != 0:
            write(path, {**ticket, "status": "REJECTED", "error": result.stderr.strip()})
            raise RuntimeError("sbatch rejected the request: " + result.stderr.strip())
        job = result.stdout.strip().split(";", 1)[0]
        need(re.fullmatch(r"\d+", job), "Unrecognized sbatch response: " + result.stdout.strip())
        ticket["job_id"] = job
        write(path, ticket)
        write(LOGS / job / "submission.json", ticket)
        print("CAST_FULL_JOB_ID=" + job, "PHASE=" + phase, "GPUS=" + str(workers),
              "PENDING=" + str(len(pending)), "REUSED=" + str(launch["reused"]), flush=True)
        print("LOGS", LOGS / (job + "_%a.out"), LOGS / (job + "_%a.err"), "RESULTS", LOGS / job)


def batch_state(plan, phase, deep=False):
    ticket = read(ticket_path(phase))
    job = ticket["job_id"]
    need(isinstance(job, str) and re.fullmatch(r"\d+", job) and ticket["plan"] == plan["sha256"],
         "No verified job receipt for " + phase)
    ids = stage_ids(plan, phase)
    complete = {sid: path for sid in ids if (path := done(plan, sid, deep=deep)) is not None}
    reports = []
    for index in range(ticket["workers"]):
        path = LOGS / job / "workers" / f"{index}.json"
        if path.is_file():
            entry = read(path)
            need(entry["job_id"] == job and entry["task"] == index and entry["plan"] == plan["sha256"],
                 "Worker receipt changed")
            reports.append(entry)
    return ticket, complete, reports


def show_status(plan, phase):
    ticket, complete, workers = batch_state(plan, phase)
    job = ticket["job_id"]
    ids = stage_ids(plan, phase)
    counted = len(complete)
    fresh = counted - ticket["reused"]
    started = [r["started_unix"] for r in workers if r.get("started_unix")]
    pending = len(ids) - counted
    print("JOB_ID", job, "PHASE", phase, "COMPLETED", f"{counted}/{len(ids)}",
          "REMAINING", pending, "FAILED_CASES", sum(r["failed"] for r in workers),
          "FAILED_WORKERS", sum(r["status"] == "FAILED" for r in workers))
    if pending and started and fresh > 0 and any(r["status"] == "RUNNING" for r in workers):
        now = time.time()
        elapsed = now - min(started)
        if elapsed > 0:
            eta = round(pending * elapsed / fresh)
            hh, tail = divmod(eta, 3600)
            mm, ss = divmod(tail, 60)
            print("ETA_HHMMSS", f"{hh:02d}:{mm:02d}:{ss:02d}", "FINISH_KST",
                  datetime.fromtimestamp(now + eta, ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"))
    elif pending:
        print("ETA_HHMMSS unavailable (no current-batch completed cases or workers have stopped)")
    else:
        print("ETA_HHMMSS 00:00:00")
    queue = control.command("squeue", "--noheader", "--jobs=" + job, "--format=%i|%T|%M|%R")
    print("QUEUE", queue.stdout.strip() or queue.stderr.strip() or "empty")
    _, details = accounting(job)
    print("ACCOUNTING", details or "pending")
    for index in range(ticket["workers"]):
        for suffix in ("out", "err"):
            path = LOGS / f"{job}_{index}.{suffix}"
            print("LOG", path)
            if path.is_file():
                with path.open("rb") as log:
                    log.seek(max(0, path.stat().st_size - 4096))
                    print("\n".join(log.read().decode(errors="replace").splitlines()[-6:]))
    print("RESULTS", LOGS / job)


def read_measured(plan, sid, path):
    result = read(path)
    need(result["sample_id"] == sid and result["plan"] == plan["sha256"] and
         result["max_new_tokens"] == CAP and set(result["rows"]) == set(CELLS),
         "Measured case identity differs: " + sid)
    for row in result["rows"].values():
        tokens = row["ids"]
        need(1 <= len(tokens) <= CAP and 32000 not in tokens[:-1] and
             (len(tokens) == CAP or tokens[-1] == 32000) and
             row["rope_factors"] == ["short"] and row["fa2_calls"] == 64 * len(tokens),
             "Case generation contract differs: " + sid)
    return result["rows"]


def paired_scores(plan, measured):
    source = STEP80 / "paired_case_metrics.json"
    need(sha(source) == PAIRED_SHA and sha(FIXTURE / LABELS) == plan["labels_sha256"],
         "Scoring inputs changed")
    old_scores = {row["sample_id"]: row for row in read(source)["cases"]}
    labels = read(FIXTURE / LABELS)
    need(set(measured) == set(old_scores) == set(plan["cases"]) and set(labels) == set(measured),
         "Scoring coverage differs from full SLAKE")
    rows = []
    for sid, result in sorted(measured.items()):
        case = plan["cases"][sid]["case"]
        got = read_measured(plan, sid, result)
        baseline = old_scores[sid]
        typ = case["answer_type"]
        need(baseline["image_sha256"] == case["image_sha256"] and baseline["answer_type"] == typ,
             "STEP80 paired score identity differs: " + sid)
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        scores = {"step80_spatial_only": baseline["scores"][REFERENCE],
                  **{cell: metric(got[cell]["prediction"], answer, typ) for cell in CELLS}}
        rows.append({"sample_id": sid, "answer_type": typ, "image_sha256": case["image_sha256"],
                     "scores": scores, "token_lengths": {cell: len(got[cell]["ids"]) for cell in CELLS}})
    return rows


def aggregate(rows):
    import numpy as np

    methods = ("step80_spatial_only", *CELLS)
    contrasts = (("visual", "step80_spatial_only"), ("public_prompt", "step80_spatial_only"),
                 ("public_prompt", "visual"))
    summary = {}
    for category in COHORT:
        group = [row for row in rows if row["answer_type"] == category]
        images = sorted({row["image_sha256"] for row in group})
        index = {value: n for n, value in enumerate(images)}
        labels = np.array([index[row["image_sha256"]] for row in group])
        counts = np.bincount(labels, minlength=len(images))
        draws = np.random.default_rng(20261127).integers(len(images), size=(10000, len(images)))
        denominator = counts[draws].sum(axis=1)
        comparisons = {}
        for left, right in contrasts:
            delta = np.array([row["scores"][left] - row["scores"][right] for row in group])
            weighted = np.bincount(labels, weights=delta, minlength=len(images))
            ci = np.percentile(100 * weighted[draws].sum(axis=1) / denominator, [2.5, 97.5])
            comparisons[left + "_minus_" + right] = {
                "delta_pp": float(100 * delta.mean()), "ci95_pp": ci.tolist(),
                "gains": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                "ties": int((delta == 0).sum()),
            }
        summary[category] = {"questions": len(group), "images": len(images),
                             "scores_x100": {method: 100 * sum(row["scores"][method] for row in group) / len(group)
                                             for method in methods},
                             "paired_contrasts": comparisons}
    return summary


def verify(plan, phase):
    ticket, measured, workers = batch_state(plan, phase, deep=True)
    job = ticket["job_id"]
    ids = stage_ids(plan, phase)
    need(set(measured) == set(ids) and len(workers) == ticket["workers"] and
         all(r["status"] == "GPU_PASS" and r["completed"] == r["assigned"] for r in workers) and
         sum(r["completed"] for r in workers) == len(ticket["pending"]),
         "Missing cases or successful workers")
    records, details = accounting(job)
    need(records is not None and all(records.get(f"{job}_{idx}") == ["COMPLETED", "0:0"]
             for idx in range(ticket["workers"])), "Array completion is unverified")
    out = LOGS / job
    report = {"status": "VERIFIED", "job_id": job, "phase": phase, "plan": plan["sha256"],
              "questions": len(ids), "outputs": len(ids) * len(CELLS), "failed": 0,
              "workers": workers, "accounting": details, "reused": ticket["reused"],
              "step80_plan": STEP80_SHA, "input_manifest": plan["input_manifest"],
              "sources": plan["sources"], "model_attention_source_sha256": pilot.inputs()["model_attention_source_sha256"]}
    if phase == "pilot":
        differences = {}
        for sid in ids:
            rows = read_measured(plan, sid, measured[sid])
            for cell, row in rows.items():
                expected = plan["pilot_prefixes"][sid][cell]
                diff = first_difference(row["ids"][:len(expected)], expected)
                if diff is not None:
                    differences[sid + "/" + cell] = diff
        write(out / "prefix-parity.json", {"job_id": job, "settings": "256 vs 16 token cap", "differences": differences})
        need(not differences, "Cap-256 canary differs from Job 504921. See " + str(out / "prefix-parity.json"))
        report["prefix_matches"] = 16
        immutable(STATE / "pilot-pass.json", {"job_id": job, "plan": plan["sha256"], "questions": 8})
    else:
        rows = paired_scores(plan, measured)
        path = out / "paired-scores.json"
        write(path, rows)
        report.update(official_scores=aggregate(rows), paired_scores_sha256=sha(path),
                      metric={"CLOSED": "substring", "OPEN": "reference-token recall",
                              "ci": "pointwise percentile bootstrap, 10000 image-cluster draws per stratum"})
    path = out / "report.json"
    write(path, report)
    print("CAST_FULL_VERIFIED", phase, job, path)
    if phase == "full":
        import json
        print(json.dumps(report["official_scores"], indent=2))
    else:
        print("PILOT_PREFIX_MATCHES", report["prefix_matches"], "/ 16")


def main():
    actions = ("prepare", "pilot", "full", "status-pilot", "status-full", "verify-pilot", "verify-full", "worker")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    parser.add_argument("launch", nargs="?")
    args = parser.parse_args()
    action = args.action
    if action == "prepare":
        prepare()
    elif action == "worker":
        worker(args.launch)
    elif action in ("pilot", "full"):
        submit(action)
    else:
        command, phase = action.split("-")
        (show_status if command == "status" else verify)(load_plan(), phase)


if __name__ == "__main__":
    main()
