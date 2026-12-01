"""Run Temporal ON through the frozen batched visual Spatial path."""
from collections import Counter
from types import SimpleNamespace

import experiment as exp
import paper_protocol as paper

PROTOCOL = "cast_temporal"
NOTES = {"CAST": "Frozen visual spatial bias, batched generate, CFG 1.5, current CFG minus 0.5 times previous CFG; first step unchanged.",
         "baseline": "VCD, DoLA, OPERA and ARCD reused from Job 506573 on the same 1061 cases.",
         "cast_off": "Job 504946 OFF outputs verified in Job 505190 are used for first-token parity and the ON-minus-OFF contrast."}


def method_settings():
    from decoders import SETTINGS

    return {**paper.method_settings(),
            "CAST": {**SETTINGS["CAST"], "temporal": True, "temporal_weights": [1.0, 0.5]}}


class AuditedCFG:
    def __init__(self, trace):
        self.trace = trace
        self.rows = trace.rows
        self.changed_steps = 0

    def __call__(self, ids, logits):
        import torch

        previous = self.trace.previous
        final = self.trace(ids, logits)
        base = self.trace.previous
        expected = base if previous is None else base - 0.5 * previous
        exp.need(torch.equal(final, expected), "Temporal formula or first step differs")
        if previous is not None:
            self.changed_steps += int(not torch.equal(final, base))
        return final


def temporal_generate(model, layers, api, data, runtime, *, pilot):
    from spatial import spatial_generate

    base = runtime.base
    audits = []

    def on_factory(guidance, temporal):
        exp.need(temporal is False, "Frozen Spatial trace call changed")
        audit = AuditedCFG(base.CFGTrace(guidance, temporal=True))
        audits.append(audit)
        return audit

    adapter = SimpleNamespace(CFGTrace=on_factory, tensor_sha=base.tensor_sha)
    result = spatial_generate(model, layers, api, data, adapter, runtime, "visual", exp.CAP)
    audit, = audits
    ids = result["generated_ids"]
    positions = result["positions"]
    lengths = result["FA2"]["query_key_lengths"]
    prefix = int(data.ids.shape[1])
    exp.need(positions == [[prefix + t, prefix if t == 0 else 1, prefix + t - 1]
                           for t in range(len(ids))]
             and len(lengths) == len(ids), "Temporal sequence did not use shared positions and cached decode")
    trace = dict(temporal=True, weight=0.5, temporal_steps=len(ids) - 1, changed_steps=audit.changed_steps,
                 first_base_sha256=audit.rows[0]["base_sha256"], prefix_tokens=prefix,
                 cached_decode_steps=len(ids) - 1)
    if pilot:
        off_traces = []

        def off_factory(guidance, temporal):
            check = base.CFGTrace(guidance, temporal)
            off_traces.append(check)
            return check

        adapter = SimpleNamespace(CFGTrace=off_factory, tensor_sha=base.tensor_sha)
        off = spatial_generate(model, layers, api, data, adapter, runtime, "visual", 2)
        count = min(2, len(ids))
        exp.need(result["branch_logits"][:count] == off["branch_logits"][:count]
                 and positions[:count] == off["positions"][:count]
                 and [row["base_sha256"] for row in audit.rows[:count]]
                 == [row["base_sha256"] for row in off_traces[0].rows[:count]]
                 and ids[0] == off["generated_ids"][0], "ON/OFF same-history pilot parity failed")
        trace["pilot_same_history_steps"] = count
    return result, trace


def check_result(plan, row):
    sid, trace = row["sample_id"], row["evidence"]
    n = len(row["ids"])
    exp.need(row["method"] == "CAST" and trace["temporal"] is True and trace["weight"] == 0.5
             and trace["temporal_steps"] == trace["cached_decode_steps"] == n - 1
             and 0 <= trace["changed_steps"] <= n - 1 and (n == 1 or trace["changed_steps"] > 0)
             and row["ids"][0] == plan["off_first_tokens"][sid],
             "Temporal activation or archived first-token parity differs: " + sid)
    if sid in plan["pilot_ids"]:
        exp.need(trace.get("pilot_same_history_steps") == min(2, n),
                 "Pilot same-history ON/OFF check is missing: " + sid)


def freeze_baseline(spec):
    job = spec["baseline_job"]
    exp.need(job == "506573", "Unexpected four-method source job")
    path = exp.LOGS / job / "report.json"
    report = exp.read(path)
    exp.need(report["sources"]["comparison"] == spec["baseline_comparison_sources"],
             "Job 506573 source package differs")
    return {"job": job, "report_sha256": exp.sha(path), **report["files"]}


def prepare():
    spec = exp.read(exp.HERE / "cast_temporal_sources.json")
    reference = freeze_baseline(spec)
    baseline, outputs, scores = paper.prior(reference)
    off, off_outputs, off_scores = paper.prior(spec["cast_off"])
    old = exp.old_plan()
    sources = exp.source_identity(PROTOCOL)
    settings = method_settings()
    cases = old["cases"]
    pilot = old["pilot_cases"]
    exp.need(set(cases) == set(scores) == set(off_scores) and len(cases) == 1061
             and Counter(v["answer_type"] for v in scores.values()) == exp.COHORT
             and len({v["image_sha256"] for v in scores.values()}) == 96
             and len(set(pilot)) == 8 and set(pilot) <= cases.keys(),
             "Question or pilot coverage differs")
    exp.need(baseline["protocol"] == "paper_full" and baseline["cohort"]["per_method"] == {m: 1061 for m in paper.METHODS}
             and baseline["cohort"]["complete"] == 4244 and baseline["cohort"]["reused_outputs"] == 956
             and not any(baseline["cohort"][k] for k in ("missing", "duplicate", "failed"))
             and baseline["conditions"] == {m: settings[m] for m in paper.METHODS}
             and off["plan"] == spec["cast_off"]["plan"]
             and off["cast_reuse"]["job"] == exp.CAST_JOB and off["cohort"]["reused_cast"] == 1061
             and off["conditions"]["CAST"] == {**{k: v for k, v in settings["CAST"].items() if k != "temporal_weights"},
                                               "temporal": False}
             and baseline["sources"]["spatial"] == off["sources"]["spatial"] == sources["spatial"]
             and baseline["fixture"] == off["fixture"] == old["input_manifest"]
             and baseline["spatial_plan"] == off["spatial_plan"] == old["sha256"]
             and baseline["eos"] == off["eos"] == exp.EOS and baseline["cap"] == off["cap"] == exp.CAP,
             "Unverified baseline results or ON/OFF conditions differ")
    exp.need(exp.sha(exp.cast_full.FIXTURE / exp.cast_full.LABELS) == old["labels_sha256"],
             "Frozen scoring labels changed")
    checkpoints = exp.checkpoint_identity(full_hash=True)
    exp.need(checkpoints == baseline["checkpoints"] == off["checkpoints"], "Frozen model or LoRA differs")
    environments = {**baseline["environments"], "CAST": off["environments"]["CAST"]}
    exp.need(all(len(environments[m]) == 1 for m in settings), "Comparison runtime is ambiguous")
    environments = {m: values[0] for m, values in environments.items()}
    first = {}
    for sid, row in cases.items():
        _, evidence = exp.validate_input(row)
        for field in ("answer_type", "image_sha256"):
            exp.need(row["case"][field] == scores[sid][field] == off_scores[sid][field],
                     "Question pairing differs: " + sid)
        for method in paper.METHODS:
            out = outputs[method, sid]
            exp.validate_result(out, method, sid, exp.verify_trace)
            exp.need(out["input_sha256"] == exp.digest(evidence) and out["environment"] == environments[method],
                     "Baseline input or inference environment differs: " + method + "/" + sid)
        prior_cast = off_outputs["CAST", sid]
        exp.validate_result(prior_cast, "CAST", sid)
        exp.need(prior_cast["reused"], "CAST OFF is missing its verified source")
        first[sid] = prior_cast["ids"][0]
    plan = dict(protocol=PROTOCOL, sources=sources, parent=exp.PARENT, spatial_plan=old["sha256"],
                fixture=baseline["fixture"], labels=old["labels_sha256"],
                methods=settings, reference={**reference, "environments": environments},
                cast_off_reference=spec["cast_off"], off_first_tokens=first,
                case_ids=sorted(cases), pilot_ids=pilot, checkpoints=checkpoints, eos=exp.EOS, cap=exp.CAP,
                reuse={"outputs": {}}, sample={"questions": 1061, "images": 96}, parameter_notes=NOTES)
    hash_ = exp.digest(plan)
    exp.immutable(exp.STATE / "plan.json", {**plan, "sha256": hash_})
    print("CAST_TEMPORAL_PREPARED", hash_, "questions", len(cases), "baseline_reused", len(outputs),
          "pilot", len(pilot), flush=True)


def score(plan, phase):
    _, archived, base_scores = paper.prior(plan["reference"])
    _, _, off_scores = paper.prior(plan["cast_off_reference"])
    path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    exp.need(exp.sha(path) == plan["labels"], "Frozen scoring labels changed")
    labels = exp.read(path)
    ids = plan["pilot_ids"] if phase == "pilot" else plan["case_ids"]
    rows, outputs = [], []
    for sid in ids:
        paired = base_scores[sid]
        typ = paired["answer_type"]
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        row = dict(sample_id=sid, image_sha256=paired["image_sha256"], answer_type=typ,
                   scores={}, reference={"CAST": off_scores[sid]["scores"]["CAST"]})
        for method in paper.METHODS:
            result = archived[method, sid]
            value = exp.metric(result["prediction"], answer, typ)
            exp.need(value == paired["scores"][method], "Archived baseline score differs: " + method + "/" + sid)
            row["scores"][method] = value
            outputs.append({**result, "origin_job_id": result["job_id"], "job_id": plan["reference"]["job"], "reused": True})
        found = exp.output(plan, "CAST", sid)
        exp.need(found is not None, "CAST ON output is missing: " + sid)
        result, job = found
        check_result(plan, result)
        exp.need(result["input_sha256"] == archived["VCD", sid]["input_sha256"], "CAST ON input differs: " + sid)
        row["scores"]["CAST"] = exp.metric(result["prediction"], answer, typ)
        outputs.append({**result, "job_id": job, "reused": False})
        rows.append(row)
    pairs = {(r["method"], r["sample_id"]) for r in outputs}
    exp.need(len(pairs) == len(outputs) == len(ids) * len(plan["methods"]), "Duplicate or missing output")
    exp.need(all(p.parent.name == "CAST" and p.stem in plan["case_ids"]
                 for p in (exp.STATE / "completed").glob("*/*.json")), "Unexpected receipts in CAST ON state")
    coverage = dict(expected=len(ids)*len(plan["methods"]), complete=len(outputs),
                    per_method=dict(Counter(r["method"] for r in outputs)), missing=[], duplicate=0,
                    reused_cast=0, reused_outputs=len(ids)*len(paper.METHODS))
    return coverage, rows, outputs, []


def render(report):
    lines = ["| 방법 | CLOSED | Δ CAST ON CLOSED %p [95% CI] | OPEN | Δ CAST ON OPEN %p [95% CI] | 출력 |",
             "|---|---:|---:|---:|---:|---|"]
    for method in report["conditions"]:
        parts = ["CAST visual · Temporal ON" if method == "CAST" else method]
        for typ in ("CLOSED", "OPEN"):
            data = report["scores"][typ]
            parts.append(f'{data["scores"][method]:.2f}')
            diff = data["baseline_minus_cast"].get(method)
            parts.append("기준" if diff is None else format_difference(diff))
        parts.append("신규 생성" if method == "CAST" else "Job 506573 재사용")
        lines.append("| " + " | ".join(parts) + " |")
    lines += ["", "| CAST ON − OFF | OFF | ON | Δ %p [95% CI] |", "|---|---:|---:|---:|"]
    for typ in ("CLOSED", "OPEN"):
        data = report["cast_on_minus_off"][typ]
        lines.append(f'| {typ} | {data["reference_scores"]["CAST"]:.2f} | {data["scores"]["CAST"]:.2f} | '
                     f'{format_difference(data["paired_contrasts"]["CAST"])} |')
    return "\n".join(lines) + "\n"


def format_difference(diff):
    lo, hi = diff["ci95_pp"]
    return f'{diff["delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'
