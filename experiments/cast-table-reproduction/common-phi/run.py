"""Run the CAST Spatial canaries directly inside a one-GPU allocation."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"
ARIEL_REBUILD = Path("/nas2/data/janthonio03/maip/cast-rebuild")
LOGS = ARIEL_REBUILD.parent / "logs"
SOURCE = BUNDLE / "source"
sys.path.insert(0, str(SOURCE))
from common import digest, need, read, sha, write

DATA_SHA = "1c61432d73f55e69707b850356dd0e559cc02c4797b5034c2c57bd2a544b13a1"
SCOPES = ("native", "split", "augmented_neutral", "visual", "public_prompt")
CAP = 16
PROCESSOR = BUNDLE / "vendor/ARegionCD/checkpoints/Phi-3.5-vision-instruct/processing_phi3_v.py"


def inputs():
    manifest = read(BUNDLE / "manifest.json")
    data = manifest["data"]
    need(manifest["sha256"] == digest(data) == DATA_SHA, "Canary manifest SHA-256 differs")
    for rel, expected in data["files"].items():
        need(sha(BUNDLE / rel) == expected, "Asset SHA-256 differs: " + rel)
    return data


def source_ids():
    return {name: sha(HERE / name) for name in ("run.py", "spatial.py", "selftest.py", "job.sh", "control.py", "runtime_env.sh")}


def locate(name, assets, given):
    def has_assets(path):
        return all((path / file).is_file() and (path / file).stat().st_size == meta["size"]
                   for file, meta in assets.items())

    nas_root = ARIEL_REBUILD.parent.parent
    path = given.absolute() if given is not None else ARIEL_REBUILD / "models" / name
    need(path.is_relative_to(nas_root) and path.resolve().is_relative_to(nas_root.resolve()),
         "Checkpoint path is outside the user NAS: " + str(path))
    if given is not None:
        need(has_assets(path), "Checkpoint path is missing expected files or sizes: " + str(path))
    return path if has_assets(path) else None


def checkpoint_paths(data, model, adapter):
    model_name, adapter_name = ("microsoft__Phi-3.5-vision-instruct", "ecoxial2007__Phi-3.5V-Med")
    assets = data["checkpoint_assets"]
    return [(locate(name, assets[name], given), assets[name])
            for name, given in ((model_name, model), (adapter_name, adapter))]


def load_source(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def environment():
    from importlib.metadata import version
    import cv2
    import flash_attn
    import peft
    import torch
    import transformers
    import torchvision

    info = {name: version(name) for name in ("torch", "transformers", "flash-attn", "peft")}
    info.update(cuda=torch.version.cuda, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                gpu_count=torch.cuda.device_count(),
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    print("SERAPH_ENV", info, flush=True)
    from transformers.utils.hub import HF_MODULES_CACHE
    modules = HERE / ".cache/huggingface/modules"
    need(Path(HF_MODULES_CACHE).resolve() == modules.resolve(), "Phi module cache is outside the pilot runtime")
    info["hf_modules_cache"] = HF_MODULES_CACHE
    need(transformers.__version__ == "4.43.0", "Use the original generation runtime Transformers 4.43.0")
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
         "Run in an allocation with one visible BF16-capable CUDA GPU")
    info["capability"] = list(torch.cuda.get_device_capability(0))
    need(info["capability"][0] >= 8, "FlashAttention 2 requires an Ampere-or-newer GPU here")
    return torch, info


def run_case(model, layers, processor, runtime, api, entry):
    import numpy as np
    from spatial import spatial_generate

    case = entry["case"]
    sid = case["id"]
    roi_path = BUNDLE / f"samples/{sid}/Draft_roi.npy"
    data = runtime.base.inputs(processor, api, case, np.load(roi_path, allow_pickle=False), roi_path)
    need(digest(data.evidence) == digest(entry["input"]), "Frozen processor input differs: " + sid)
    results = {}
    for scope in SCOPES:
        print("SERAPH_CASE", sid, scope, flush=True)
        results[scope] = spatial_generate(model, layers, api, data, runtime.base, runtime, scope, CAP)
    native = results["native"]
    need(all(r["first_layer_rope"]["rows"][0]["inv_freq_sha256"] ==
             native["first_layer_rope"]["rows"][0]["inv_freq_sha256"] for r in results.values()),
         "Prefill RoPE differs across conditions: " + sid)
    split = results["split"]
    for scope in SCOPES[2:]:
        result = results[scope]
        checked = 0
        for i, (left, right) in enumerate(zip(split["branch_logits"], result["branch_logits"])):
            need(left["conditional_sha256"] == right["conditional_sha256"],
                 "Conditional logits changed on same history: " + sid + "/" + scope)
            checked += 1
            if split["generated_ids"][i] != result["generated_ids"][i]:
                break
        result["same_history_conditional_exact_steps"] = checked
    return {"sample_id": sid, "answer_type": case["answer_type"],
            "roi_visual_tokens": entry["input"]["roi_visual_tokens"], "results": results,
            "native_B2_prefix_match": native["generated_ids"] == entry["B2_prefix"],
            "visual_STEP80_prefix_match": results["visual"]["generated_ids"] == entry["STEP80_prefix"],
            "historical_prefixes": {"B2": entry["B2_prefix"], "STEP80": entry["STEP80_prefix"]},
            "STEP80_result_sha256": entry["STEP80_result_sha256"]}


def summarize(results):
    active = [item for item in results if item["roi_visual_tokens"]]
    need(len(results) == 8 and len(active) == 4 and
         all(set(item["results"]) == set(SCOPES) for item in results), "Missing cases or conditions")
    influence = {}
    cached = {}
    for scope in ("visual", "public_prompt"):
        influence[scope] = sum(
            r["results"][scope]["branch_logits"][0]["unconditional_sha256"] !=
            r["results"]["augmented_neutral"]["branch_logits"][0]["unconditional_sha256"] for r in active)
        cached[scope] = sum(
            "1" in r["results"][scope]["FA2"]["first_layer_attention_reference"] for r in results)
    need(all(influence.values()), "No nonempty ROI changed unconditional logits")
    need(all(cached.values()), "Missing weighted cached-decode evidence")
    return {"questions": len(results), "outputs": len(results) * len(SCOPES),
            "native_B2_prefix_matches": sum(item["native_B2_prefix_match"] for item in results),
            "visual_STEP80_prefix_matches": sum(item["visual_STEP80_prefix_match"] for item in results),
            "nonempty_unconditional_prefill_changes": influence, "weighted_cached_decode_cases": cached,
            "sequence_differences": {scope + "_vs_" + control: sum(
                item["results"][scope]["generated_ids"] != item["results"][control]["generated_ids"] for item in results)
                for scope, control in (("split", "native"), ("augmented_neutral", "split"),
                                       ("visual", "augmented_neutral"), ("public_prompt", "visual"))}}


def run(args):
    need(os.environ.get("SLURM_JOB_ID"), "Submit the pilot through sbatch")
    data = inputs()
    paths = checkpoint_paths(data, args.model, args.adapter)
    need(all(path is not None for path, _ in paths),
         "Checkpoint directories unresolved. Run probe and use verified --model and --adapter paths")
    torch, env = environment()
    out = args.out.resolve()
    expected = LOGS / os.environ["SLURM_JOB_ID"]
    need(out == expected.resolve() and out.is_relative_to(LOGS.resolve()),
         "Job output must use its NAS logs directory")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(out, data, paths, torch, env)


def load_model(data, paths, torch, fixture):
    import runtime
    from selftest import run as selftest
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for path, assets in paths:
        for file, meta in assets.items():
            asset = path / file
            print("SERAPH_CHECKPOINT", asset, flush=True)
            need(asset.stat().st_size == meta["size"] and sha(asset) == meta["sha256"],
                 "Checkpoint SHA-256 differs: " + str(asset))
    model_path, adapter_path = [str(path) for path, _ in paths]
    runtime.base.FIXTURE = fixture
    v3 = load_source("cast_frozen_v3", SOURCE / "v3.py")
    api = SimpleNamespace(v=v3, guidance=load_source("cast_public_guidance", SOURCE / "guidance.py"))
    selftest(v3.augment, v3.last_query_fp32_reference)
    sys.path.insert(0, str(BUNDLE / "vendor"))
    vendor = load_source("cast_frozen_processor", PROCESSOR)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    need(tokenizer.eos_token_id == 32000, "Tokenizer EOS differs")
    processor = vendor.Phi3VProcessor(
        vendor.Phi3VImageProcessor.from_pretrained(model_path, num_crops=16, local_files_only=True), tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
        trust_remote_code=True, _attn_implementation="flash_attention_2", local_files_only=True)
    model.load_adapter(adapter_path)
    model.to("cuda:0").eval()
    layers = [module for module in model.modules() if type(module).__name__ == "Phi3FlashAttention2"]
    need(len(layers) == 32 and [layer.layer_idx for layer in layers] == list(range(32)) and
         all(layer.head_dim == 96 for layer in layers) and model.dtype == torch.bfloat16 and
         model.model._attn_implementation == "flash_attention_2", "Phi dtype or attention backend differs")
    model_src = sha(inspect.getsourcefile(type(layers[0])))
    need(model_src == data["model_attention_source_sha256"], "Loaded Phi attention source SHA-256 differs")
    need(model.config.eos_token_id == model.generation_config.eos_token_id == 2 and
         not model.generation_config.do_sample, "Historical generation defaults differ")
    return model, layers, processor, runtime, api, model_src


def run_locked(out, data, paths, torch, env):

    progress = out / "progress.json"
    need(not progress.exists(), "Output already has a run; use a new --out directory")
    state = {"status": "LOADING", "host": socket.gethostname(), "pid": os.getpid(),
             "job_id": os.environ.get("SLURM_JOB_ID"), "completed": 0, "failed": 0,
             "total": 8, "environment": env, "manifest_sha256": DATA_SHA, "sources": source_ids()}
    write(progress, state)
    print("SERAPH_RUN", out, "PID", state["pid"], "JOB_ID", state["job_id"], flush=True)
    try:
        model, layers, processor, runtime, api, model_src = load_model(data, paths, torch, BUNDLE)
        state.update(status="RUNNING", started_unix=time.time(), model_source_sha256=model_src)
        write(progress, state)
        results = []
        hashes = {}
        for entry in data["cases"]:
            result = run_case(model, layers, processor, runtime, api, entry)
            path = out / (result["sample_id"] + ".json")
            write(path, result)
            hashes[path.name] = sha(path)
            results.append(result)
            state["completed"] = len(results)
            write(progress, state)
        summary = summarize(results)
        report = out / "report.json"
        write(report, {**state, **summary, "status": "GPU_PASS", "files": hashes,
                       "model_path": str(paths[0][0]), "adapter_path": str(paths[1][0]), "max_new_tokens": CAP,
                       "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()})
        state.update(status="GPU_PASS", report_sha256=sha(report), finished_unix=time.time())
        write(progress, state)
        print("SERAPH_SPATIAL_GPU_PASS", report, flush=True)
    except BaseException as error:
        failed = int(state["status"] == "RUNNING" and state["completed"] < 8)
        state.update(status="FAILED", failed=failed, error=repr(error), finished_unix=time.time())
        write(progress, state)
        raise


def status(out, verify):
    path = out / "progress.json"
    state = read(path) if path.is_file() else {"status": "WAITING", "completed": 0, "failed": 0}
    done = state["completed"]
    now = time.time()
    remaining = 8 - done
    eta = 0 if state["status"] == "GPU_PASS" else None
    start = state.get("started_unix")
    if state["status"] == "RUNNING" and start is not None and done:
        eta = round(remaining * (now - start) / done)
    finish = "pending"
    hms = "pending (awaiting first result)" if state["status"] == "RUNNING" else "pending (" + state["status"] + ")"
    if eta is not None:
        hms = f"{eta // 3600:02d}:{eta // 60 % 60:02d}:{eta % 60:02d}"
        finish = ("completed" if remaining == 0 else
                  datetime.fromtimestamp(now + eta, ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"))
    print("STATE", state["status"], "PID", state.get("pid"), "JOB_ID", state.get("job_id") or out.name,
          "COMPLETED", f"{done}/8", "REMAINING", remaining, "FAILED", state["failed"],
          "ETA_HHMMSS", hms, "FINISH_KST", finish)
    if not verify:
        return
    report_path = out / "report.json"
    need(state["status"] == "GPU_PASS" and done == 8 and sha(report_path) == state["report_sha256"],
         "Expected complete GPU report")
    report = read(report_path)
    need(report["sources"] == state["sources"] == source_ids() and report["manifest_sha256"] == DATA_SHA,
         "Source or data identity differs")
    expected_names = {row["case"]["id"] + ".json" for row in inputs()["cases"]}
    need(set(report["files"]) == expected_names, "Case inventory differs")
    results = []
    for name, expected in report["files"].items():
        need(sha(out / name) == expected, "Result SHA-256 differs: " + name)
        results.append(read(out / name))
    need(all(report[key] == value for key, value in summarize(results).items()), "Report totals differ")
    print("SERAPH_SPATIAL_VERIFIED", report_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("probe", "run", "status", "verify"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, default=LOGS / os.environ.get("SLURM_JOB_ID", ""))
    args = parser.parse_args()
    if args.action == "probe":
        data = inputs()
        paths = checkpoint_paths(data, args.model, args.adapter)
        print("SERAPH_PYTHON", sys.executable, flush=True)
        print("SERAPH_MODEL", paths[0][0], "SERAPH_ADAPTER", paths[1][0], flush=True)
        environment()
        need(all(path is not None for path, _ in paths), "Checkpoint directories unresolved")
        print("SERAPH_SPATIAL_PREFLIGHT_PASS", flush=True)
    elif args.action == "run":
        run(args)
    else:
        status(args.out, args.action == "verify")


if __name__ == "__main__":
    main()
