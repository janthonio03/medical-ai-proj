"""Run the public README's ARCD FA2 mode against the frozen eager control."""
from collections import Counter

import experiment as exp
import paper_protocol as paper

PROTOCOL = "arcd_fa2"
METHOD = "ARCD"
BACKEND = "flash_attention_2"
BOX_RULE = "disjoint_mask_public_box"


def method_settings():
    settings = paper.method_settings()[METHOD]
    return {METHOD: {**settings, "backend": BACKEND, "disjoint_mask": "public_box",
                     "attention_bias": "disabled_by_public_fa2_hook_dispatch"}}


def generate(model, layers, data, cfg_class):
    import torch
    from decoders import arcd_generate
    from spatial import decoder_key_bias

    # The public installer attaches the additive hook only to Phi3Attention.
    exp.need(all(type(layer).__name__ == "Phi3FlashAttention2" for layer in layers),
             "Expected the same decoder class bypassed by the public FA2 hook dispatch")
    probe = torch.ones(data.ids.shape, dtype=torch.float32, device=model.device)
    with decoder_key_bias(layers, probe, exp.CAP, "native", (None, None)) as audit:
        ids, trace = arcd_generate(model, layers, data, cfg_class, additive_attention=False)
        evidence = audit()
    trace.update(fa2_calls=evidence["kernel_calls"], fa2_kernel=evidence["kernel"],
                 fa2_paths=[list(item) for item in evidence["kernel_paths"]])
    return ids, trace


def verify_attention(trace, count):
    exp.need(trace["attention_calls"] == 0 and trace["attention_bias"] == 0.0
             and trace["fa2_calls"] == 32 * count and trace["fa2_kernel"] == "flash_attn_func"
             and trace["fa2_paths"] == [["native", 96, 2]],
             "ARCD public FA2 kernel or hook evidence differs")
    exp.need(0 <= trace["contrast_steps"] <= count and
             (trace["embedding_delta"] > 0 and trace["contrast_steps"] > 0
              if trace["roi_tokens"] else trace["embedding_delta"] == 0),
             "ARCD FA2 embedding attenuation or contrast evidence differs")


def pilot_cases(paired, annotations, roi_tokens):
    pilot, images = [], set()
    by_type = {kind: sorted(sid for sid, row in paired.items() if row["answer_type"] == kind)
               for kind in exp.COHORT}
    for kind, ids in by_type.items():
        box = next((s for s in ids if annotations[s]["roi_rule"] == BOX_RULE
                    and paired[s]["image_sha256"] not in images), None)
        empty = next((s for s in ids if roi_tokens[s] == 0), None)
        exp.need(box is not None and empty is not None, "Missing ARCD FA2 pilot coverage: " + kind)
        pilot.extend((box, empty))
        images.update(paired[s]["image_sha256"] for s in (box, empty))
    for ids in by_type.values():
        for _ in range(2):
            sid = next(s for s in ids if paired[s]["image_sha256"] not in images)
            pilot.append(sid)
            images.add(paired[sid]["image_sha256"])
    exp.need(len(set(pilot)) == 8 and len(images) == 7, "Unexpected ARCD FA2 pilot coverage")
    return sorted(pilot)


def prepare():
    references = exp.read(exp.HERE / "arcd_fa2_reference.json")
    eager, outputs, paired = paper.prior(references["eager"])
    original, _, cast_scores = paper.prior(references["cast_on"])
    old = exp.old_plan()
    sources = exp.source_identity(PROTOCOL)
    checkpoints = exp.checkpoint_identity(full_hash=True)
    annotations = exp.read(exp.HERE / "paper_subset.json")["annotations"]
    legacy = exp.read(exp.HERE / "paper_506523.json")["annotations"]
    label_path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    prior_settings = {**paper.method_settings()[METHOD], "disjoint_mask": "public_box"}
    exp.need(eager["job"] == "506838" and eager["protocol"] == "followup"
             and original["job"] == "506729" and original["protocol"] == "cast_temporal"
             and eager["conditions"][METHOD] == prior_settings and original["conditions"]["CAST"]["temporal"]
             and all(eager["reference"][k] == v for k, v in references["cast_on"].items())
             and all(not any(report["cohort"][k] for k in ("missing", "duplicate", "failed"))
                     for report in (eager, original))
             and eager["sources"]["spatial"] == original["sources"]["spatial"] == sources["spatial"]
             and all(eager["sources"]["comparison"][name] == sources["comparison"][name]
                     for name in ("paper_protocol.py", "paper_subset.json", "paper_roi.zip", "paper_506523.json"))
             and eager["fixture"] == original["fixture"] == old["input_manifest"]
             and eager["spatial_plan"] == original["spatial_plan"] == old["sha256"]
             and eager["checkpoints"] == original["checkpoints"] == checkpoints
             and eager["eos"] == original["eos"] == exp.EOS and eager["cap"] == original["cap"] == exp.CAP
             and exp.sha(label_path) == old["labels_sha256"],
             "ARCD archived control or fixed generation identity differs")
    [eager_env] = eager["environments"][METHOD]
    [fa2_env] = original["environments"]["CAST"]
    env_fields = {"backend", "attention_class", "vision_attention_classes"}
    exp.need(eager_env["backend"] == "eager" and eager_env["dtype"] == "torch.bfloat16"
             and fa2_env["backend"] == BACKEND and fa2_env["attention_class"] == "Phi3FlashAttention2"
             and fa2_env["vision_attention_classes"] == ["CLIPAttentionFA2"]
             and {k: v for k, v in eager_env.items() if k not in env_fields}
             == {k: v for k, v in fa2_env.items() if k not in env_fields},
             "Eager and FA2 controls differ outside attention backends")
    case_ids = sorted(old["cases"])
    corrected = set(eager["targets"][METHOD])
    exp.need(len(case_ids) == eager["cohort"]["per_method"][METHOD] == 1061
             and set(case_ids) == set(paired) == set(cast_scores) == set(annotations)
             and Counter(r["answer_type"] for r in paired.values()) == exp.COHORT
             and len({r["image_sha256"] for r in paired.values()}) == 96 and len(corrected) == 11,
             "ARCD full-cohort or corrected-box coverage differs")
    inputs, roi_tokens = {}, {}
    for sid in case_ids:
        annotation = annotations[sid]
        if sid in corrected:
            annotation = {k: annotation[k] for k in ("bbox", "size", "source")} | {"roi_rule": BOX_RULE}
            annotations[sid] = annotation
        expected_legacy = sid in legacy and sid not in corrected
        if expected_legacy:
            exp.need({k: v for k, v in annotation.items() if k != "roi_rule"} == legacy[sid],
                     "Archived ROI geometry differs: " + sid)
        old_annotation = legacy[sid] if expected_legacy else annotation
        out = outputs[METHOD, sid]
        exp.validate_result(out, METHOD, sid, exp.verify_trace)
        trace = out["evidence"]
        _, input_evidence = exp.validate_input(old["cases"][sid])
        inputs[sid] = exp.digest(input_evidence)
        roi_tokens[sid] = trace["roi_tokens"]
        exp.need(trace["annotation_sha256"] == exp.digest(old_annotation)
                 and all(trace[k] == annotation[field] for k, field in (("roi_rule", "roi_rule"), ("roi_source", "source")))
                 and out["input_sha256"] == inputs[sid] and out["environment"] == eager_env
                 and all(paired[sid][k] == cast_scores[sid][k] == old["cases"][sid]["case"][k]
                         for k in ("image_sha256", "answer_type"))
                 and paired[sid]["cast_temporal_on"] == cast_scores[sid]["scores"]["CAST"],
                 "ARCD control input, ROI or CAST pairing differs: " + sid)
    pilot = pilot_cases(paired, annotations, roi_tokens)
    plan = dict(protocol=PROTOCOL, parent=exp.PARENT, sources=sources, spatial_plan=old["sha256"],
                fixture=old["input_manifest"], labels=old["labels_sha256"], checkpoints=checkpoints,
                eos=exp.EOS, cap=exp.CAP, methods=method_settings(),
                reference={**references["eager"], "environments": {METHOD: fa2_env}},
                eager_environment=eager_env, cast_on_reference=references["cast_on"],
                case_ids=case_ids, pilot_ids=pilot, annotations=annotations, inputs=inputs, roi_tokens=roi_tokens,
                reuse={"outputs": {}}, sample={"questions": 1061, "images": 96},
                parameter_notes={"ARCD": "README FA2 dispatch: embedding attenuation + CFG; no additive attention hook. "
                                         "Same visual-only ROI as 506838; global backend also changes vision attention."})
    identity = exp.digest(plan)
    exp.immutable(exp.STATE / "plan.json", {**plan, "sha256": identity})
    print("SLAKE_ARCD_FA2_PREPARED", identity, "questions", len(case_ids), "pilot", len(pilot),
          "control", references["eager"]["job"], "empty_roi", sum(n == 0 for n in roi_tokens.values()), flush=True)


def check_result(plan, row):
    sid = row["sample_id"]
    paper.check_settings(plan, METHOD, sid, row["evidence"])
    exp.need(row["method"] == METHOD and row["input_sha256"] == plan["inputs"][sid]
             and row["environment"] == plan["reference"]["environments"][METHOD]
             and row["evidence"]["roi_tokens"] == plan["roi_tokens"][sid],
             "ARCD FA2 input, runtime or ROI differs from eager: " + sid)


def score(plan, phase):
    _, saved, paired = paper.prior(plan["reference"])
    path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    exp.need(exp.sha(path) == plan["labels"], "Evaluation labels changed")
    labels = exp.read(path)
    ids = plan["pilot_ids"] if phase == "pilot" else plan["case_ids"]
    rows, outputs, missing = [], [], []
    for sid in ids:
        found = exp.output(plan, METHOD, sid)
        if found is None:
            missing.append(sid)
            continue
        row, job = found
        control, original = saved[METHOD, sid], paired[sid]
        typ = original["answer_type"]
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        reference = exp.metric(control["prediction"], answer, typ)
        exp.need(reference == original["scores"][METHOD], "Archived eager score differs: " + sid)
        rows.append(dict(sample_id=sid, image_sha256=original["image_sha256"], answer_type=typ,
                         scores={METHOD: exp.metric(row["prediction"], answer, typ)}, reference={METHOD: reference},
                         cast_temporal_on=original["cast_temporal_on"],
                         changed_tokens=row["ids"] != control["ids"],
                         changed_predictions=row["prediction"] != control["prediction"]))
        outputs.append({**row, "job_id": job, "reused": False})
    exp.need(not missing, "Missing ARCD FA2 outputs: " + repr(missing))
    coverage = dict(expected=len(ids), complete=len(outputs), missing=[], duplicate=0,
                    per_method={METHOD: len(outputs)}, reused_cast=0, reused_outputs=0,
                    paired_eager_controls=len(outputs),
                    arcd_empty_visual_roi=sum(out["evidence"]["roi_tokens"] == 0 for out in outputs))
    return coverage, rows, outputs, []


def report_details(report, rows, outputs, plan):
    report["eager_environment"] = plan["eager_environment"]
    report["cast_on_reference"] = plan["cast_on_reference"]
    report["pilot_ids"] = plan["pilot_ids"]
    report["changed"] = {k: sum(r[k] for r in rows) for k in ("changed_tokens", "changed_predictions")}
    report["table_1"] = dict(zip(exp.COHORT, paper.PAPER[METHOD]))
    report["fa2_evidence"] = {k: sum(out["evidence"][k] for out in outputs)
                              for k in ("fa2_calls", "attention_calls", "embedding_calls", "contrast_steps")}
    cast = [{**r, "reference": {METHOD: r["cast_temporal_on"]}} for r in rows]
    report["versus_cast_on"] = exp.aggregate(cast, (METHOD,), reference_field="reference")


def render(report):
    lines = ["| 유형 | ARCD eager | ARCD FA2 | Δ FA2 − eager %p [95% CI] | CAST Table 1 ARCD |",
             "|---|---:|---:|---:|---:|"]
    for typ in exp.COHORT:
        data = report["scores"][typ]
        diff = data["paired_contrasts"][METHOD]
        lo, hi = diff["ci95_pp"]
        lines.append(f'| {typ} | {data["reference_scores"][METHOD]:.2f} | {data["scores"][METHOD]:.2f} | '
                     f'{diff["delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}] | {report["table_1"][typ]:.2f} |')
    lines += ["", f'FA2 evidence {report["fa2_evidence"]}', f'Changed outputs {report["changed"]}']
    return "\n".join(lines) + "\n"
