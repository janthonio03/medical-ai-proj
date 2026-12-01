"""Same-question tests of the ARCD appendix decoding parameters."""
from collections import Counter

import experiment as exp

METHODS = ("VCD", "DoLA", "OPERA")
COHORT = {"CLOSED": 126, "OPEN": 113}
PARAMETER_NOTES = {
    "source": "https://arxiv.org/html/2512.17189v1#A2",
    "VCD_gamma_0.1": "No mapping to the released VCD noise implementation. Keep its original diffusion schedule.",
    "DoLA": "Use appendix candidate layers. Keep the Phi mature head, plausibility threshold and repetition penalty.",
    "OPERA": "Use appendix beam, candidate, scale, penalty and retrospection threshold values.",
}


def method_settings():
    from decoders import SETTINGS

    return {
        "VCD": {**SETTINGS["VCD"], "alpha": 0.35, "beta": 0.03, "noise_step": 250},
        "DoLA": {**SETTINGS["DoLA"], "layers": [2, 4, 6, 8]},
        "OPERA": {**SETTINGS["OPERA"], "beams": 3, "candidates": 4, "scale": 40.0,
                  "penalty": 0.85, "threshold": 15},
    }


def check_settings(method, trace, settings):
    fields = {"VCD": ("alpha", "beta", "noise_step"),
              "DoLA": ("layers",),
              "OPERA": ("beams", "candidates", "scale", "threshold", "penalty")}[method]
    exp.need(all(trace[k] == settings[k] for k in fields), f"Actual appendix settings differ: {method}")
    if method == "DoLA":
        exp.need({int(k) for k in trace["selected_layers"]} <= set(settings["layers"]),
                 "DoLA selected a layer outside the appendix candidate list")


def controls(reference):
    root = exp.LOGS / reference["job"]
    for rel, field in (("report.json", "report_sha256"),
                       ("paired-scores.json", "paired-scores.json"), ("outputs.json", "outputs.json")):
        exp.need(exp.sha(root / rel) == reference[field], "Job 505190 reference hash differs for " + rel)
    summary = exp.read(root / "report.json")
    exp.need(summary["status"] == "SLAKE_VERIFIED" and summary["job"] == "505190"
             and summary["phase"] == "full" and summary["plan"] == reference["plan"]
             and summary["fixture"] == reference["fixture"], "Control is not the verified Job 505190 run")
    old_scores = exp.read(root / "paired-scores.json")
    old_outputs = exp.read(root / "outputs.json")
    scores = {r["sample_id"]: r for r in old_scores}
    outputs = {(r["method"], r["sample_id"]): r for r in old_outputs}
    exp.need(len(scores) == len(old_scores) == 1061 and len(outputs) == len(old_outputs) == 5305,
             "Old score or output sizes changed")
    return summary, scores, outputs


def prepare():
    frozen = exp.read(exp.HERE / "appendix_subset.json")
    reference = frozen["reference"]
    summary, previous, outputs = controls(reference)
    from decoders import SETTINGS

    exp.need(all(summary["conditions"][m] == SETTINGS[m] for m in METHODS)
             and summary["eos"] == exp.EOS and summary["cap"] == exp.CAP,
             "Reference generation settings changed")
    old = exp.old_plan()
    exp.need(old["sha256"] == summary["spatial_plan"] and old["input_manifest"] == reference["fixture"],
             "The original SLAKE fixture changed")
    selected = frozen["cases"]
    pilot = frozen["pilot_ids"]
    exp.need(Counter(r["answer_type"] for r in selected.values()) == COHORT
             and len({r["image_sha256"] for r in selected.values()}) == 91
             and len(set(pilot)) == 8 and set(pilot) <= selected.keys()
             and Counter(selected[s]["answer_type"] for s in pilot) == {"CLOSED": 4, "OPEN": 4},
             "Unexpected appendix cohort or pilot")
    for sid, identity in selected.items():
        case = old["cases"][sid]["case"]
        _, evidence = exp.validate_input(old["cases"][sid])
        exp.need(all(case[k] == previous[sid][k] == v for k, v in identity.items()),
                 "Control cohort identity differs: " + sid)
        exp.need(all(outputs[m, sid]["input_sha256"] == exp.digest(evidence)
                     and outputs[m, sid]["environment"] == reference["environments"][m] for m in METHODS),
                 "Control preprocessing or runtime identity differs: " + sid)
    exp.need(exp.sha(exp.cast_full.FIXTURE / exp.cast_full.LABELS) == old["labels_sha256"],
             "Official answer file changed")
    checkpoints = exp.checkpoint_identity(full_hash=True)
    exp.need(checkpoints == summary["checkpoints"], "Reference model or LoRA identity changed")
    plan = dict(protocol="appendix", sources=exp.source_identity("appendix"), parent=exp.PARENT,
                spatial_plan=old["sha256"], fixture=reference["fixture"], labels=old["labels_sha256"],
                case_ids=sorted(selected), pilot_ids=pilot, checkpoints=checkpoints, eos=exp.EOS, cap=exp.CAP,
                methods=method_settings(), reference=reference, reuse={"outputs": {}},
                parameter_notes=PARAMETER_NOTES,
                sample={k: v for k, v in frozen.items() if k not in ("cases", "reference", "pilot_ids")})
    identity = exp.digest(plan)
    exp.immutable(exp.STATE / "plan.json", {**plan, "sha256": identity})
    print("APPENDIX_PREPARED", identity, "questions", len(selected), "images", 91,
          "pilot", len(pilot), "control", reference["job"], flush=True)


def score(plan, phase):
    _, old_scores, old_outputs = controls(plan["reference"])
    labels_path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    exp.need(exp.sha(labels_path) == plan["labels"], "Official evaluation labels changed")
    labels = exp.read(labels_path)
    ids = plan["pilot_ids"] if phase == "pilot" else plan["case_ids"]
    rows, outputs, missing = [], [], []
    for sid in ids:
        old = old_scores[sid]
        typ = old["answer_type"]
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        row = dict(sample_id=sid, answer_type=typ, image_sha256=old["image_sha256"],
                   scores={}, reference={}, changed_tokens={})
        for method in METHODS:
            found = exp.output(plan, method, sid)
            if found is None:
                missing.append([method, sid])
                continue
            result, job = found
            prev = old_outputs[method, sid]
            exp.need(result["input_sha256"] == prev["input_sha256"]
                     and result["environment"] == prev["environment"],
                     f"Appendix and control conditions differ outside decoding: {method}/{sid}")
            if method == "VCD":
                exp.need(all(result["evidence"][k] == prev["evidence"][k]
                             for k in ("noise_seed", "sample_seed")), "VCD random seeds changed")
            control_score = exp.metric(prev["prediction"], answer, typ)
            exp.need(control_score == old["scores"][method], f"Control score changed: {method}/{sid}")
            row["scores"][method] = exp.metric(result["prediction"], answer, typ)
            row["reference"][method] = control_score
            row["changed_tokens"][method] = result["ids"] != prev["ids"]
            outputs.append({**result, "job_id": job, "reused": False})
        rows.append(row)
    expected = {(m, sid) for m in METHODS for sid in plan["case_ids"]}
    unexpected = [(p.parent.name, p.stem) for p in (exp.STATE / "completed").glob("*/*.json")
                  if (p.parent.name, p.stem) not in expected]
    exp.need(not missing and not unexpected, "Missing or unexpected appendix outputs: " + str([missing, unexpected]))
    return (dict(expected=len(ids) * len(METHODS), complete=len(outputs),
                 per_method=dict(Counter(r["method"] for r in outputs)), missing=missing,
                 duplicate=len(outputs) - len({(r["method"], r["sample_id"]) for r in outputs}),
                 reused_cast=0, reused_control=len(outputs)), rows, outputs, [])


def render(report):
    header = "| 방법 | CLOSED 기존 → 부록 | Δ CLOSED %p [95% CI] | OPEN 기존 → 부록 | Δ OPEN %p [95% CI] |"
    lines = [header, "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        cells = [method]
        for typ in COHORT:
            data = report["scores"][typ]
            diff = data["paired_contrasts"][method]
            ci = diff["ci95_pp"]
            cells += [f'{data["reference_scores"][method]:.2f} → {data["scores"][method]:.2f}',
                      f'{diff["delta_pp"]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]']
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
