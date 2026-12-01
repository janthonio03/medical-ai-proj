"""Paired corrections to the archived two-method SLAKE comparison."""
from collections import Counter
from functools import cache
from zipfile import ZipFile

import experiment as exp
import paper_protocol as paper

PROTOCOL = "followup"
METHODS = ("OPERA", "ARCD")
BOX_RULE = "disjoint_mask_public_box"


def method_settings():
    settings = paper.method_settings()
    return {
        "OPERA": {**settings["OPERA"], "rejection_history": "official"},
        "ARCD": {**settings["ARCD"], "disjoint_mask": "public_box"},
    }


def roi_targets(annotations, archive):
    import numpy as np
    from PIL import Image

    targets = {}
    for sid, item in annotations.items():
        if "mask" not in item:
            continue
        width, height = item["size"]
        x0, y0, x1, y1 = map(int, item["bbox"])
        left, top = max(0, min(x0, width - 1)), max(0, min(y0, height - 1))
        right, bottom = max(0, min(x1, width)), max(0, min(y1, height))
        exp.need(left < right and top < bottom, "Empty ARCD source box: " + sid)
        pixels = np.asarray(paper.read_mask(archive, item)) == item["mask_value"]
        intersection = int(pixels[top:bottom, left:right].sum())
        if intersection == 0:
            targets[sid] = dict(bbox=item["bbox"], original_rule=item["roi_rule"],
                                mask_value=item["mask_value"], mask_sha256=item["mask_sha256"],
                                mask_pixels=int(pixels.sum()), overlap_pixels=intersection)
    return targets


def target_cases(annotations, archive, outputs):
    return {
        "OPERA": {sid: {"old_rollbacks": out["evidence"]["rollbacks"]}
                  for (method, sid), out in sorted(outputs.items())
                  if method == "OPERA" and out["evidence"]["rollbacks"] >= 3},
        "ARCD": roi_targets(annotations, archive),
    }


def corrected_annotation(old):
    return {k: old[k] for k in ("bbox", "size", "source")} | {"roi_rule": BOX_RULE}


def pilot_cases(targets, paired):
    selected = {}
    for method, cases in targets.items():
        sids = sorted(cases, key=lambda sid: (-cases[sid].get("old_rollbacks", 0), sid))
        balanced = []
        for typ in exp.COHORT:
            group = [sid for sid in sids if paired[sid]["answer_type"] == typ]
            distinct = {}
            for sid in group:
                distinct.setdefault(paired[sid]["image_sha256"], sid)
            priority = list(distinct.values())
            balanced.extend((priority + [sid for sid in group if sid not in priority])[:2])
        selected[method] = sorted(balanced)
    return selected


def planned(plan, phase):
    cases = plan["pilot_targets"] if phase == "pilot" else plan["targets"]
    return [(method, sid) for method in METHODS for sid in sorted(cases[method])]


def fingerprint(result):
    evidence = {k: v for k, v in result["evidence"].items()
                if k not in ("annotation_sha256", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")}
    return exp.digest({**{k: result[k] for k in ("ids", "prediction", "input_sha256", "environment")},
                       "evidence": evidence})


@cache
def prior_annotations():
    return exp.read(exp.HERE / "paper_subset.json")["annotations"]


def prepare():
    reference = exp.read(exp.HERE / "followup_reference.json")
    prior, outputs, paired = paper.prior(reference)
    # The final report froze every input, model and output of the baseline job.
    baseline_ref = {k: v for k, v in prior["reference"].items() if k != "environments"}
    baseline, control, baseline_scores = paper.prior(baseline_ref)
    old = exp.old_plan()
    sources = exp.source_identity(PROTOCOL)
    settings = method_settings()
    original_settings = paper.method_settings()
    input_path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    checkpoints = exp.checkpoint_identity(full_hash=True)
    cases = sorted(old["cases"])
    annotations = prior_annotations()
    legacy_annotations = exp.read(exp.HERE / "paper_506523.json")["annotations"]
    exp.need(reference["job"] == "506729" and prior["protocol"] == "cast_temporal"
             and prior["conditions"]["CAST"]["temporal"] and baseline_ref["job"] == "506573"
             and baseline["protocol"] == "paper_full"
             and all(prior["cohort"]["per_method"][m] == baseline["cohort"]["per_method"][m] == 1061
                     and prior["conditions"][m] == baseline["conditions"][m] == original_settings[m]
                     for m in METHODS)
             and not any(run["cohort"][key] for run in (prior, baseline) for key in ("missing", "duplicate", "failed"))
             and prior["sources"]["spatial"] == baseline["sources"]["spatial"] == sources["spatial"]
             and all(baseline["sources"]["comparison"][n] == sources["comparison"][n] for n in
                     ("decoders.py", "paper_protocol.py", "appendix_protocol.py",
                      "paper_subset.json", "paper_roi.zip", "paper_506523.json"))
             and prior["fixture"] == baseline["fixture"] == old["input_manifest"]
             and prior["spatial_plan"] == baseline["spatial_plan"] == old["sha256"]
             and prior["checkpoints"] == baseline["checkpoints"] == checkpoints
             and prior["eos"] == baseline["eos"] == exp.EOS and prior["cap"] == baseline["cap"] == exp.CAP
             and exp.sha(input_path) == old["labels_sha256"],
             "Final reference source, checkpoint, scoring or generation contract differs")
    environments = {m: prior["reference"]["environments"][m] for m in METHODS}
    exp.need(len(cases) == 1061 and set(cases) == set(paired) == set(baseline_scores) == set(annotations)
             and set(legacy_annotations) == set(baseline["reused_ids"])
             and Counter(r["answer_type"] for r in paired.values()) == exp.COHORT
             and len({r["image_sha256"] for r in paired.values()}) == 96,
             "Frozen question coverage differs")

    validation = {"annotations": annotations, "methods": original_settings,
                  "subset_annotation_sha256": {sid: exp.digest(a) for sid, a in legacy_annotations.items()}}
    for sid in cases:
        case = old["cases"][sid]
        _, evidence = exp.validate_input(case)
        exp.need(all(case["case"][k] == paired[sid][k] == baseline_scores[sid][k]
                     for k in ("image_sha256", "answer_type")), "Unpaired question: " + sid)
        legacy = sid in legacy_annotations
        if legacy:
            exp.need({k: v for k, v in annotations[sid].items() if k != "roi_rule"} == legacy_annotations[sid],
                     "Original ARCD geometry differs: " + sid)
        for method in METHODS:
            out, source = outputs[method, sid], control[method, sid]
            exp.validate_result(out, method, sid, exp.verify_trace)
            paper.check_settings(validation, method, sid, out["evidence"], legacy_subset=legacy)
            exp.need(out["reused"] and out["job_id"] == baseline_ref["job"]
                     and out["origin_job_id"] == source["job_id"]
                     and all(out[k] == source[k] for k in ("ids", "prediction", "input_sha256", "evidence", "environment"))
                     and out["input_sha256"] == exp.digest(evidence)
                     and out["environment"] == environments[method]
                     and paired[sid]["scores"][method] == baseline_scores[sid]["scores"][method],
                     "Archived input, output, environment or score differs: " + method + "/" + sid)
    with ZipFile(exp.HERE / "paper_roi.zip") as masks:
        targets = target_cases(annotations, masks, outputs)
    pilot = pilot_cases(targets, paired)
    exp.need({m: len(v) for m, v in targets.items()} == {"OPERA": 19, "ARCD": 11}
             and all(x["original_rule"] == "published_mask_label" for x in targets["ARCD"].values())
             and all(len(ids) == 4 for ids in pilot.values()), "Audited follow-up cohorts differ")
    pilot_controls = {m: {sid: fingerprint(outputs[m, sid]) for sid in ids} for m, ids in pilot.items()}
    plan = dict(protocol=PROTOCOL, parent=exp.PARENT, sources=sources, spatial_plan=old["sha256"],
                fixture=prior["fixture"], labels=old["labels_sha256"], checkpoints=checkpoints,
                eos=exp.EOS, cap=exp.CAP, methods=settings, reference={**reference, "environments": environments},
                targets=targets, pilot_targets=pilot, pilot_controls=pilot_controls, case_ids=cases,
                pilot_ids=sorted({sid for ids in pilot.values() for sid in ids}),
                annotations={sid: corrected_annotation(annotations[sid]) for sid in targets["ARCD"]},
                reuse={"outputs": {}}, sample={"questions": len(cases), "images": 96},
                parameter_notes={"OPERA": "Only rejection history changed; <=2 original rollbacks are invariant.",
                                 "ARCD": "Disjoint masks replaced by their public boxes using visual-only merge rasterization."})
    identity = exp.digest(plan)
    exp.immutable(exp.STATE / "plan.json", {**plan, "sha256": identity})
    print("SLAKE_FOLLOWUP_PREPARED", identity, "OPERA", len(targets["OPERA"]), "ARCD", len(targets["ARCD"]),
          "pilot", len(planned(plan, "pilot")), "reused", 2 * len(cases) - len(planned(plan, "full")), flush=True)
    print("TARGETS", {m: list(ids) for m, ids in targets.items()}, "PILOT", pilot, flush=True)


def replay_control(plan, method, sid, case, loaded):
    settings = paper.method_settings()[method]
    annotation = prior_annotations()[sid] if method == "ARCD" else None
    original = exp.generate(method, sid, case, loaded, settings, annotation)
    token_trace = fingerprint(original)
    exp.need(token_trace == plan["pilot_controls"][method][sid],
             "Pilot did not reproduce Job 506729 control: " + method + "/" + sid)
    print("SLAKE_PILOT_CONTROL_MATCH", method, sid, flush=True)
    return token_trace


def check_result(plan, result):
    method, sid = result["method"], result["sample_id"]
    exp.need(sid in plan["targets"][method], "Unexpected follow-up case: " + method + "/" + sid)
    evidence = result["evidence"]
    paper.check_settings(plan, method, sid, evidence)
    if method == "OPERA":
        events = evidence["rollback_events"]
        exp.need(evidence["rejection_history"] == "official" and len(events) == evidence["rollbacks"]
                 and len(events) >= 3 and all(0 <= pos < length < exp.CAP and type(previous) is bool
                                             for length, pos, previous in events),
                 "OPERA rejection history or rollback evidence differs: " + sid)
    else:
        exp.need(evidence["roi_tokens"] > 0, "ARCD public box produced no visual tokens: " + sid)
    if "pilot_control_sha256" in evidence:
        exp.need(evidence["pilot_control_sha256"] == plan["pilot_controls"][method][sid],
                 "Invalid pilot control replay: " + sid)


def score(plan, phase):
    _, archived, paired = paper.prior(plan["reference"])
    path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    exp.need(exp.sha(path) == plan["labels"], "Evaluation labels changed")
    labels = exp.read(path)
    ids = plan["pilot_ids"] if phase == "pilot" else plan["case_ids"]
    fresh = set(planned(plan, phase))
    rows, outputs, missing = [], [], []
    for sid in ids:
        old = paired[sid]
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        typ = old["answer_type"]
        row = dict(sample_id=sid, image_sha256=old["image_sha256"], answer_type=typ,
                   scores={}, reference={}, changed_tokens={}, changed_predictions={})
        for method in METHODS:
            original = archived[method, sid]
            reused = (method, sid) not in fresh
            result, job = original, plan["reference"]["job"]
            if not reused:
                found = exp.output(plan, method, sid)
                if found is None:
                    missing.append((method, sid))
                    continue
                result, job = found
                if sid in plan["pilot_targets"][method]:
                    exp.need(result["evidence"].get("pilot_control_sha256") == plan["pilot_controls"][method][sid],
                             "Paired control replay is missing: " + method + "/" + sid)
            exp.need(result["input_sha256"] == original["input_sha256"]
                     and result["environment"] == original["environment"]
                     and exp.metric(original["prediction"], answer, typ) == old["scores"][method],
                     "Scoring or reproducibility control differs: " + method + "/" + sid)
            row["scores"][method] = exp.metric(result["prediction"], answer, typ)
            row["reference"][method] = old["scores"][method]
            row["changed_tokens"][method] = result["ids"] != original["ids"]
            row["changed_predictions"][method] = result["prediction"] != original["prediction"]
            row["cast_temporal_on"] = old["scores"]["CAST"]
            outputs.append({**result, "job_id": job, "reused": reused})
        rows.append(row)
    allowed = set(planned(plan, "full"))
    extra = {(p.parent.name, p.stem) for p in (exp.STATE / "completed").glob("*/*.json")} - allowed
    exp.need(not missing and not extra, "Missing or unexpected follow-up outputs: " + repr([missing, extra]))
    return (dict(expected=len(ids) * len(METHODS), complete=len(outputs), reused_cast=0,
                 per_method=dict(Counter(r["method"] for r in outputs)),
                 reused_outputs=sum(r["reused"] for r in outputs),
                 reused_per_method=dict(Counter(r["method"] for r in outputs if r["reused"])),
                 new_per_method=dict(Counter(r["method"] for r in outputs if not r["reused"])),
                 arcd_empty_visual_roi=sum(r["evidence"]["roi_tokens"] == 0 for r in outputs if r["method"] == "ARCD"),
                 duplicate=0, missing=[]), rows, outputs, [])


def report_details(report, rows, outputs, plan):
    report["targets"] = plan["targets"]
    report["pilot_targets"] = plan["pilot_targets"]
    report["pilot_controls"] = plan["pilot_controls"]
    report["table_1"] = {m: dict(zip(exp.COHORT, paper.PAPER[m])) for m in METHODS}
    report["changed"] = {m: {field: sum(row[field][m] for row in rows)
                             for field in ("changed_tokens", "changed_predictions")} for m in METHODS}
    cast_rows = [{**r, "reference": {m: r["cast_temporal_on"] for m in METHODS}} for r in rows]
    report["versus_cast_on"] = exp.aggregate(cast_rows, METHODS, reference_field="reference")
    report["target_results"] = [
        dict(method=out["method"], sample_id=out["sample_id"], job=out["job_id"],
             **{k: out["evidence"][k] for k in (("rollback_events",) if out["method"] == "OPERA" else ("roi_tokens",))})
        for out in outputs if not out["reused"]]


def render(report):
    if report["phase"] == "pilot":
        lines = ["파일럿 동일 환경 재생 검사 통과 · 아래 표본은 수정 대상 문항입니다.", "",
                 "| 방법 | 기존 경로 재현 | 새 생성 | 토큰 변경 | 답변 변경 |",
                 "|---|---:|---:|---:|---:|"]
        for m in METHODS:
            counts = report["changed"][m]
            n = report["cohort"]["new_per_method"][m]
            lines.append(f'| {m} | {n} | {n} | {counts["changed_tokens"]} | {counts["changed_predictions"]} |')
        return "\n".join(lines) + "\n"
    lines = ["| 방법 | CLOSED 기존 → 수정 | Δ CLOSED %p [95% CI] | CAST 논문 CLOSED | OPEN 기존 → 수정 | Δ OPEN %p [95% CI] | CAST 논문 OPEN | 새 생성 / 재사용 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        cells = [m]
        for typ in exp.COHORT:
            stats = report["scores"][typ]
            change = stats["paired_contrasts"][m]
            lo, hi = change["ci95_pp"]
            cells.extend([f'{stats["reference_scores"][m]:.2f} → {stats["scores"][m]:.2f}',
                          f'{change["delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]',
                          f'{report["table_1"][m][typ]:.2f}'])
        counts = report["cohort"]
        cells.append(f'{counts["new_per_method"][m]} / {counts["reused_per_method"][m]}')
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
