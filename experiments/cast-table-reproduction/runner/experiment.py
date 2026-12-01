"""Frozen SLAKE cohort, GPU inference, CAST reuse and paired scoring."""
import inspect
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = Path("/nas2/data/janthonio03/maip")
SPATIAL = Path(os.environ.get("CAST_SPATIAL_SOURCE", ROOT / "cast-spatial-slake-full"))
sys.path.insert(0, str(SPATIAL))
import full as cast_full
import run as cast_run
from common import digest, immutable, metric, need, read, sha, write

LOGS = ROOT / "logs"
STATE = HERE / "state"
METHODS = ("VCD", "DoLA", "OPERA", "ARCD", "CAST")
CAST_JOB = "504946"
PARENT = "ccaca531c5128ecf12bdd40b21b84f7965a2c857"
COHORT = {"CLOSED": 416, "OPEN": 645}
EOS, CAP = 32000, 256


def source_identity(protocol=None):
    need(sha(SPATIAL / "SHA256SUMS") == "78fc888658a49138cdff79feeadf1ff1c6fd5fe635d40772ab39ed201ce007a5",
         "Spatial reference manifest differs from the archived package")
    spatial = {rel: expected for expected, rel in
               (line.split(maxsplit=1) for line in (SPATIAL / "SHA256SUMS").read_text().splitlines())}
    need(all(sha(SPATIAL / rel) == value for rel, value in spatial.items()), "Spatial reference source changed")
    relative = ("experiment.py", "decoders.py", "opera.py", "submit.py", "run.sh",
                "job.sh", "upstream.json", "OPERA-LICENSE")
    if protocol == "appendix":
        relative += ("appendix_protocol.py", "appendix_subset.json")
    if protocol == "paper_full":
        relative += ("appendix_protocol.py", "appendix_subset.json", "paper_protocol.py",
                     "paper_subset.json", "paper_roi.zip", "paper_506523.json")
    if protocol == "cast_temporal":
        relative += ("cast_temporal.py", "cast_temporal_sources.json", "paper_protocol.py", "appendix_protocol.py")
    if protocol == "followup":
        relative += ("followup.py", "followup_reference.json", "paper_protocol.py", "appendix_protocol.py",
                     "paper_subset.json", "paper_roi.zip", "paper_506523.json", "verify_download.py")
    if protocol == "arcd_fa2":
        relative += ("arcd_fa2.py", "arcd_fa2_reference.json", "paper_protocol.py", "appendix_protocol.py",
                     "paper_subset.json", "paper_roi.zip", "paper_506523.json", "verify_download.py")
    return {"spatial": spatial, "comparison": {rel: sha(HERE / rel) for rel in relative}}


def old_plan():
    path = SPATIAL / "state/plan.json"
    info = read(path)
    body = cast_full.plan_body(path, "sha256")
    need(body["sources"] == cast_full.sources() and body["cells"] == ["visual", "public_prompt"]
         and body["max_new_tokens"] == CAP and body["step80_plan"] == cast_full.STEP80_SHA
         and body["step84_plan"] == cast_full.STEP84_SHA, "Original Spatial plan contract changed")
    return info


def checkpoint_identity(full_hash=False):
    manifest = cast_run.inputs()
    paths = cast_run.checkpoint_paths(manifest, None, None)
    identity = {}
    for path, assets in paths:
        need(path is not None, "Expected NAS model or LoRA not found")
        for rel, asset in assets.items():
            file = path / rel
            stat = file.stat()
            if full_hash:
                need(sha(file) == asset["sha256"], "Checkpoint hash changed: " + str(file))
            identity[str(file)] = {**asset, "mtime_ns": stat.st_mtime_ns}
    return identity


def archived_outputs(plan):
    report_path = LOGS / CAST_JOB / "report.json"
    report = read(report_path)
    need(report["job_id"] == CAST_JOB and report["status"] == "VERIFIED" and report["failed"] == 0
         and report["questions"] == 1061 and report["outputs"] == 2122
         and report["phase"] == "full" and report["plan"] == plan["sha256"]
         and report["sources"] == plan["sources"] and report["input_manifest"] == plan["input_manifest"]
         and report["model_attention_source_sha256"] == cast_run.inputs()["model_attention_source_sha256"],
         "Job 504946 report does not match the frozen Spatial plan")
    need(all(w["dtype"] == "bfloat16" and w["backend"] == "flash_attention_2"
             and w["status"] == "GPU_PASS" for w in report["workers"]), "CAST execution conditions differ")
    scores = LOGS / CAST_JOB / "paired-scores.json"
    need(sha(scores) == report["paired_scores_sha256"], "Prior score hash changed")
    prior = read(scores)
    by_id = {row["sample_id"]: row for row in prior}
    need(len(prior) == len(by_id) == len(plan["cases"]) and by_id.keys() == plan["cases"].keys(),
         "Prior scores have gaps or duplicate IDs")
    receipts = {}
    for sid, entry in sorted(plan["cases"].items()):
        path = cast_full.done(plan, sid, deep=True)
        need(path is not None, "Missing archived CAST output: " + sid)
        row = cast_full.read_measured(plan, sid, path)["visual"]
        case, old = entry["case"], by_id[sid]
        need(old["image_sha256"] == case["image_sha256"] and old["answer_type"] == case["answer_type"]
             and old["token_lengths"]["visual"] == len(row["ids"]), "Prior CAST pairing differs: " + sid)
        receipts[sid] = {"path": str(path), "sha256": sha(path), "score": old["scores"]["visual"]}
    for typ, score in {"CLOSED": 67.79, "OPEN": 44.00}.items():
        group = [r["scores"]["visual"] for r in prior if r["answer_type"] == typ]
        need(round(100 * sum(group) / len(group), 2) == score, "Archived CAST aggregate differs")
    return {"job": CAST_JOB, "report_sha256": sha(report_path), "scores_sha256": sha(scores),
            "outputs": receipts}


def prepare():
    source = source_identity()
    old = old_plan()
    cases = old["cases"]
    fixture = cast_full.FIXTURE
    need(len(cases) == sum(COHORT.values()) and
         len({r["case"]["image_sha256"] for r in cases.values()}) == 96, "Incorrect SLAKE size")
    need({typ: sum(r["case"]["answer_type"] == typ for r in cases.values()) for typ in COHORT} == COHORT,
         "Incorrect SLAKE answer types")
    need(len(old["pilot_cases"]) == 8 and set(old["pilot_cases"]) <= cases.keys(), "Invalid pilot IDs")
    need(sha(fixture / cast_full.LABELS) == old["labels_sha256"], "Official scoring labels changed")
    for sid, row in cases.items():
        case = row["case"]
        need(sid == case["id"] and re.fullmatch(r"slake-en-test-\d{4}", sid)
             and set(case) == {"id", "image_sha256", "portable_image", "question", "answer_type",
                               "existing_input_identity"}, "Unexpected frozen case fields")
        validate_input(row)
    identity = checkpoint_identity(full_hash=True)
    config = read(cast_run.ARIEL_REBUILD / "models/microsoft__Phi-3.5-vision-instruct/config.json")
    need(old["max_prefix_length"] + CAP <= config["original_max_position_embeddings"],
         "Prefix and generation cross Phi short RoPE regime")
    try:
        reuse = archived_outputs(old)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print("CAST_REUSE_UNAVAILABLE", repr(exc), flush=True)
        reuse = {"reason": str(exc), "outputs": {}}
    plan = dict(sources=source, parent=PARENT, spatial_plan=old["sha256"], cohort=COHORT,
                fixture=old["input_manifest"], labels=old["labels_sha256"], case_ids=sorted(cases),
                pilot_ids=old["pilot_cases"], checkpoints=identity, eos=EOS, cap=CAP,
                methods=read(HERE / "upstream.json")["settings"], reuse=reuse)
    immutable(STATE / "plan.json", {**plan, "sha256": digest(plan)})
    print("SLAKE_PREPARED", digest(plan), "questions", len(cases), "archived_CAST", len(reuse["outputs"]))


def load_plan():
    plan = read(STATE / "plan.json")
    key = plan.pop("sha256")
    need(key == digest(plan) and plan["sources"] == source_identity(plan.get("protocol")), "Comparison plan or source changed")
    return {**plan, "sha256": key}


def validate_input(row):
    case = row["case"]
    base = cast_full.STEP80 / "samples" / case["id"]
    roi, proof = base / "Draft_roi.npy", base / "Draft_inputs.json"
    need(sha(cast_full.FIXTURE / case["portable_image"]) == case["image_sha256"] and
         sha(roi) == row["proofs"][roi.name] and sha(proof) == row["proofs"][proof.name],
         "Frozen image or Draft input changed: " + case["id"])
    evidence = read(proof)
    need(not evidence["gt_answer_passed_to_processor"] and not evidence["GT_bbox_or_object_channels_passed"],
         "Annotation passed into generation: " + case["id"])
    return roi, evidence


def load_model(plan, backend):
    import torch
    from importlib.metadata import version
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils.hub import HF_MODULES_CACHE
    import runtime
    from selftest import run as selftest

    need(checkpoint_identity() == plan["checkpoints"], "NAS model or adapter changed after hashing")
    need(version("transformers") == "4.43.0" and torch.cuda.device_count() == 1
         and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported(),
         "Expected Transformers 4.43.0 and one Ampere-or-newer BF16 GPU")
    need(Path(HF_MODULES_CACHE).resolve() == (HERE / ".cache/huggingface/modules").resolve(),
         "Unexpected Hugging Face module cache")
    paths = cast_run.checkpoint_paths(cast_run.inputs(), None, None)
    model_path, adapter = [str(path) for path, _ in paths]
    runtime.base.FIXTURE = cast_full.FIXTURE
    v3 = cast_run.load_source("cast_frozen_v3", cast_run.SOURCE / "v3.py")
    api = SimpleNamespace(v=v3, guidance=cast_run.load_source("cast_public_guidance",
                                                              cast_run.SOURCE / "guidance.py"))
    selftest(v3.augment, v3.last_query_fp32_reference)
    sys.path.insert(0, str(cast_run.BUNDLE / "vendor"))
    vendor = cast_run.load_source("cast_frozen_processor", cast_run.PROCESSOR)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    need(tokenizer.eos_token_id == EOS, "Phi tokenizer EOS mismatch")
    processor = vendor.Phi3VProcessor(
        vendor.Phi3VImageProcessor.from_pretrained(model_path, num_crops=16, local_files_only=True), tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True,
        _attn_implementation=backend)
    model.load_adapter(adapter)
    model.to("cuda:0").eval()
    layers = [layer.self_attn for layer in model.model.layers]
    kind = "Phi3FlashAttention2" if backend == "flash_attention_2" else "Phi3Attention"
    model_sha = sha(inspect.getsourcefile(type(layers[0])))
    need(model_sha == cast_run.inputs()["model_attention_source_sha256"] and
         len(layers) == 32 and [layer.layer_idx for layer in layers] == list(range(32))
         and all(type(layer).__name__ == kind and layer.head_dim == 96 for layer in layers)
         and model.model._attn_implementation == backend and model.dtype == torch.bfloat16,
         "Actual Phi attention implementation, layout, or dtype differs")
    need(model.generation_config.eos_token_id == model.config.eos_token_id == 2
         and not model.generation_config.do_sample, "Native generation configuration differs")
    env = {p: version(p) for p in ("torch", "transformers", "flash-attn", "peft")}
    vision_blocks = model.model.vision_embed_tokens.img_processor.vision_model.encoder.layers
    env["vision_attention_classes"] = sorted({type(layer.self_attn).__name__ for layer in vision_blocks})
    env.update(dtype=str(model.dtype), backend=model.model._attn_implementation, attention_class=kind,
               model_source_sha256=model_sha, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), gpu_capability=list(torch.cuda.get_device_capability()))
    return model, layers, processor, runtime, api, env


def generate(method, sid, row, loaded, settings=None, annotation=None, *, temporal_pilot=False):
    import numpy as np
    import torch
    from decoders import arcd_generate, contrast_generate
    from opera import opera_generate
    from spatial import spatial_generate

    roi, evidence = validate_input(row)
    model, layers, processor, runtime, api, env = loaded
    with torch.inference_mode():
        if annotation is None:
            data = runtime.base.inputs(processor, api, row["case"], np.load(roi, allow_pickle=False), roi)
            need(digest(data.evidence) == digest(evidence), "Processed input differs from frozen reference: " + sid)
        else:
            from paper_protocol import annotation_inputs
            data = annotation_inputs(processor, api, runtime.base, row["case"], evidence, annotation)
        if method in ("VCD", "DoLA"):
            calls = []
            hook = layers[0].register_forward_hook(lambda _module, _args, _out: calls.append(1))
            try:
                ids, trace = contrast_generate(method, model, data, sid, settings)
            finally:
                hook.remove()
            trace["fa2_layer0_calls"] = len(calls)
        elif method == "OPERA":
            ids, trace = opera_generate(model, layers[-1], data, settings)
        elif method == "ARCD":
            if settings and settings.get("backend") == "flash_attention_2":
                from arcd_fa2 import generate as generate_fa2
                ids, trace = generate_fa2(model, layers, data, api.guidance.ProbCFGLogitsProcessor)
            else:
                ids, trace = arcd_generate(model, layers, data, api.guidance.ProbCFGLogitsProcessor)
            if annotation is not None:
                trace.update(annotation_sha256=digest(annotation), roi_source=annotation["source"],
                             roi_rule=annotation["roi_rule"])
        else:
            temporal_trace = {}
            if settings and settings.get("temporal"):
                from cast_temporal import temporal_generate
                result, temporal_trace = temporal_generate(model, layers, api, data, runtime, pilot=temporal_pilot)
            else:
                result = spatial_generate(model, layers, api, data, runtime.base, runtime, "visual", CAP)
            ids = result["generated_ids"]
            trace = {"rope_factors": result["first_layer_rope"]["factors"],
                     "fa2_calls": result["FA2"]["kernel_calls"],
                     "attention_reference": result["FA2"]["first_layer_attention_reference"],
                     "roi_tokens": evidence["roi_visual_tokens"], **temporal_trace}
        prediction = processor.batch_decode([ids], skip_special_tokens=True)[0].strip().strip(".")
    result = dict(method=method, sample_id=sid, ids=ids, prediction=prediction, evidence=trace,
                  input_sha256=digest(evidence), environment=env)
    validate_result(result, method, sid, evidence=verify_trace)
    return result


def verify_trace(row):
    trace, n = row["evidence"], len(row["ids"])
    method = row["method"]
    if method in ("VCD", "DoLA"):
        need(trace["steps"] == n == trace["fa2_layer0_calls"] and trace["contrast_steps"] > 0
             and trace["filtered_steps"] > 0 and trace["cache_dtype"] == "torch.bfloat16", "Contrast or plausibility filter did not activate")
        if method == "VCD":
            need(trace["noise_rms"] > 0, "VCD noise did not activate")
        else:
            need(sum(trace["selected_layers"].values()) == n, "DoLA premature layer selection missing")
    elif method == "OPERA":
        need(trace["probes"] == trace.get("candidates", 5) * trace["steps"] and trace["steps"] == trace["retrospection_checks"]
             and trace["penalty_steps"] > 0 and trace["attention_dtype"] == "torch.bfloat16",
             "OPERA attention candidate penalty did not activate")
        need(trace["cache_policy"] == "shared_prefix_suffix_only" and trace["prefix_cache_rows"] == 1
             and trace["probe_retained_layers"] == 0 and trace["prefix_cache_bytes"] > 0
             and trace["cuda_peak_reserved_bytes"] >= trace["cuda_peak_allocated_bytes"] > 0,
             "OPERA cache or GPU peak-memory evidence is missing")
    elif method == "ARCD":
        need(trace["embedding_calls"] == 1 and trace["cfg_steps"] == n,
             "ARCD embedding or CFG execution count differs")
        if row["environment"]["backend"] == "flash_attention_2":
            from arcd_fa2 import verify_attention
            verify_attention(trace, n)
        else:
            need(trace["attention_calls"] == 32 * n, "ARCD eager attention hook did not execute")
            if trace["roi_tokens"]:
                need(trace["embedding_delta"] > 0 and trace["attention_bias"] > 0 and trace["contrast_steps"] > 0,
                     "ARCD annotated attention and perturbation did not activate")
    else:
        need(trace["rope_factors"] == ["short"] and trace["fa2_calls"] == 64 * n
             and trace["attention_reference"], "CAST FA2 instrumentation did not pass")


def validate_result(row, method, sid, evidence=None):
    tokens = row["ids"]
    need(row["sample_id"] == sid and row["method"] == method and isinstance(row["prediction"], str)
         and all(type(tok) is int and tok >= 0 for tok in tokens) and 1 <= len(tokens) <= CAP
         and EOS not in tokens[:-1] and (len(tokens) == CAP or tokens[-1] == EOS),
         f"Output identity or termination differs: {method}/{sid}")
    if evidence:
        evidence(row)


def record_path(method, sid):
    return STATE / "completed" / method / (sid + ".json")


def read_artifact(plan, method, sid, artifact, source_plan=None):
    row = read(artifact)
    validate_result(row, method, sid, verify_trace)
    need(row["plan"] == (source_plan or plan["sha256"])
         and row["environment"]["backend"] == plan["methods"][method]["backend"]
         and row["environment"]["dtype"] == "torch.bfloat16", "Runtime identity, backend or precision differs")
    if plan.get("protocol") == "appendix":
        from appendix_protocol import check_settings
        check_settings(method, row["evidence"], plan["methods"][method])
    if plan.get("protocol") == "paper_full":
        from paper_protocol import check_settings
        check_settings(plan, method, sid, row["evidence"])
    if plan.get("protocol") == "cast_temporal":
        from cast_temporal import check_result
        check_result(plan, row)
    if plan.get("protocol") == "followup":
        from followup import check_result
        check_result(plan, row)
    if plan.get("protocol") == "arcd_fa2":
        from arcd_fa2 import check_result
        check_result(plan, row)
    return row


def output(plan, method, sid):
    path = record_path(method, sid)
    if not path.is_file():
        return None
    rec = read(path)
    need(rec["plan"] == plan["sha256"] and re.fullmatch(r"\d+", rec["job"]),
         "Receipt plan or Slurm job differs")
    artifact = LOGS / rec["job"] / "cases" / method / (sid + ".json")
    need(sha(artifact) == rec["sha256"], "Output integrity failed: " + str(artifact))
    source_plan = rec.get("source_plan")
    if source_plan:
        imported = read(STATE / "r1-import.json")
        need(method in ("VCD", "DoLA") and imported["plan"] == plan["sha256"]
             and imported["job"] == rec["job"] and imported["source_plan"] == source_plan
             and imported["outputs"][method][sid] == rec["sha256"],
             "Imported case provenance differs: " + str(artifact))
    return read_artifact(plan, method, sid, artifact, source_plan=source_plan), rec["job"]


def reuse_cast(plan, sid):
    item = plan["reuse"]["outputs"][sid]
    path = Path(item["path"])
    need(sha(path) == item["sha256"], "Prior CAST result hash changed: " + sid)
    row = read(path)["rows"]["visual"]
    result = {**row, "sample_id": sid, "method": "CAST", "reused": True,
              "job_id": path.parent.parent.name}
    validate_result(result, "CAST", sid)
    return result


def worker(launch_id):
    import gc
    import torch
    from decoders import SETTINGS
    need(re.fullmatch(r"[0-9a-f]{32}", launch_id), "Invalid launch ID")
    plan = load_plan()
    protocol = plan.get("protocol")
    if protocol == "appendix":
        from appendix_protocol import method_settings
        expected_settings = method_settings()
    elif protocol == "paper_full":
        from paper_protocol import method_settings
        expected_settings = method_settings()
    elif protocol == "cast_temporal":
        from cast_temporal import method_settings
        expected_settings = method_settings()
    elif protocol == "followup":
        from followup import method_settings
        expected_settings = method_settings()
    elif protocol == "arcd_fa2":
        from arcd_fa2 import method_settings
        expected_settings = method_settings()
    else:
        expected_settings = SETTINGS
    need(expected_settings == plan["methods"], "Frozen method settings differ from decoder constants")
    launch = read(STATE / "launches" / (launch_id + ".json"))
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    need(re.fullmatch(r"\d+", job) and plan["sha256"] == launch["plan"], "Invalid Slurm launch")
    assignment = launch["assignments"][task]
    previous = old_plan()
    need(previous["sha256"] == plan["spatial_plan"], "Original CAST plan changed")
    run_dir = LOGS / job
    progress_path = run_dir / "workers" / f"{task}.json"
    progress = dict(task=task, status="LOADING", completed={}, failed=0, durations={}, assigned=len(assignment))
    loaded, backend, active = None, None, None
    write(progress_path, progress)
    try:
        for method, sid in assignment:
            active = [method, sid]
            need(not record_path(method, sid).exists(), "Duplicate assignment: " + repr(active))
            next_backend = plan["methods"][method]["backend"]
            if next_backend != backend:
                loaded = None
                gc.collect()
                torch.cuda.empty_cache()
                loaded = load_model(plan, next_backend)
                backend = next_backend
                progress.setdefault("environments", {})[backend] = loaded[-1]
            if protocol:
                need(loaded[-1] == plan["reference"]["environments"][method],
                     "GPU or runtime differs from the verified control: " + method)
            progress.update(status="RUNNING", active=active)
            write(progress_path, progress)
            print("SLAKE_CASE", method, sid, flush=True)
            start = time.monotonic()
            annotation = plan["annotations"][sid] if protocol in ("paper_full", "followup", "arcd_fa2") and method == "ARCD" else None
            if protocol == "followup" and launch["phase"] == "pilot":
                from followup import replay_control
                control = replay_control(plan, method, sid, previous["cases"][sid], loaded)
            result = generate(method, sid, previous["cases"][sid], loaded,
                              plan["methods"][method] if protocol else None, annotation,
                              temporal_pilot=protocol == "cast_temporal" and launch["phase"] == "pilot")
            if protocol == "cast_temporal":
                from cast_temporal import check_result
                check_result(plan, result)
            if protocol == "followup":
                from followup import check_result
                if launch["phase"] == "pilot":
                    result["evidence"]["pilot_control_sha256"] = control
                check_result(plan, result)
            if protocol == "arcd_fa2":
                from arcd_fa2 import check_result
                check_result(plan, result)
            artifact = run_dir / "cases" / method / (sid + ".json")
            need(not artifact.exists(), "Duplicate output path: " + str(artifact))
            write(artifact, {**result, "plan": plan["sha256"]})
            immutable(record_path(method, sid), {"job": job, "plan": plan["sha256"], "sha256": sha(artifact)})
            progress["completed"][method] = progress["completed"].get(method, 0) + 1
            progress["durations"][method] = progress["durations"].get(method, 0) + time.monotonic() - start
            write(progress_path, progress)
            active = None
        progress.update(status="GPU_PASS", active=None)
        write(progress_path, progress)
    except BaseException as error:
        progress.update(status="FAILED", failed=int(active is not None), active=active, error=repr(error))
        write(progress_path, progress)
        raise


def aggregate(rows, methods=METHODS, *, reference_field=None):
    import numpy as np

    images = sorted({r["image_sha256"] for r in rows})
    image_index = {v: i for i, v in enumerate(images)}
    draws = np.random.default_rng(20261127).integers(len(images), size=(10000, len(images)))
    result = {}
    for kind in COHORT:
        group = [row for row in rows if row["answer_type"] == kind]
        clusters = np.array([image_index[row["image_sha256"]] for row in group])
        counts = np.bincount(clusters, minlength=len(images))
        totals = counts[draws].sum(-1)
        valid = totals > 0
        values = {m: np.array([row["scores"][m] for row in group]) for m in methods}
        contrasts = {}
        reference = {m: np.array([row[reference_field][m] for row in group])
                     for m in methods} if reference_field else {}
        for m in methods:
            if not reference_field and m == "CAST":
                continue
            baseline = reference[m] if reference_field else values["CAST"]
            delta = values[m] - baseline
            cluster_delta = np.bincount(clusters, weights=delta, minlength=len(images))
            sample = 100 * cluster_delta[draws[valid]].sum(-1) / totals[valid]
            contrasts[m] = dict(delta_pp=float(100 * delta.mean()),
                                ci95_pp=np.percentile(sample, [2.5, 97.5]).tolist(),
                                gains=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                                ties=int((delta == 0).sum()))
        result[kind] = dict(questions=len(group), images=int((counts > 0).sum()),
                            scores={m: float(100 * vals.mean()) for m, vals in values.items()},
                            baseline_minus_cast=contrasts)
        if reference_field:
            result[kind].pop("baseline_minus_cast")
            result[kind].update(paired_contrasts=contrasts,
                                reference_scores={m: float(100 * v.mean()) for m, v in reference.items()})
    return result


def score(plan, phase):
    old = old_plan()
    need(old["sha256"] == plan["spatial_plan"], "Original CAST plan changed")
    path = cast_full.FIXTURE / cast_full.LABELS
    need(sha(path) == plan["labels"], "Official evaluation labels changed")
    labels = read(path)
    need(set(labels) == set(plan["case_ids"]), "Official label coverage differs")
    pilot = phase == "pilot"
    ids = plan["pilot_ids"] if pilot else plan["case_ids"]
    allow_reuse = bool(plan["reuse"]["outputs"]) and (pilot or read(STATE / "pilot_verified.json")["cast_parity"])
    rows, results, issues, mismatches = [], [], [], []
    for sid in ids:
        case = old["cases"][sid]["case"]
        typ = case["answer_type"]
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        row = dict(sample_id=sid, image_sha256=case["image_sha256"], answer_type=typ, scores={})
        for method in METHODS:
            archived = method == "CAST" and allow_reuse and sid in plan["reuse"]["outputs"]
            if archived and not pilot:
                result = reuse_cast(plan, sid)
            else:
                found = output(plan, method, sid)
                if found is None:
                    issues.append([method, sid])
                    continue
                result, result_job = found
                result = {**result, "job_id": result_job, "reused": False}
                if archived and result["ids"] != reuse_cast(plan, sid)["ids"]:
                    mismatches.append(sid)
                    archived = False
            value = metric(result["prediction"], answer, typ)
            if archived:
                need(value == plan["reuse"]["outputs"][sid]["score"], "Independent CAST re-score differs: " + sid)
            row["scores"][method] = value
            results.append(result)
        rows.append(row)
    counts = {method: sum(r["method"] == method for r in results) for method in METHODS}
    coverage = dict(expected=len(ids) * len(METHODS), complete=len(results), per_method=counts,
                    missing=issues, duplicate=len(results) - len({(r["method"], r["sample_id"]) for r in results}),
                    reused_cast=sum(r["reused"] for r in results))
    expected = {(m, sid) for sid in plan["case_ids"] for m in METHODS}
    unexpected = [(p.parent.name, p.stem) for p in (STATE / "completed").glob("*/*.json")
                  if (p.parent.name, p.stem) not in expected]
    need(not unexpected and not issues and coverage["duplicate"] == 0, "Incomplete or unexpected outputs: " + repr(coverage))
    if pilot:
        need(any(r["method"] == "ARCD" and r["evidence"]["roi_tokens"] for r in results)
             and any(r["method"] == "CAST" and r["evidence"]["roi_tokens"] for r in results),
             "Pilot lacks a nonempty ROI for ARCD or CAST")
    return coverage, rows, results, mismatches
