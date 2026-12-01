"""CPU contract checks with upstream Phi source, tiny weights and synthetic inputs."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import decoders
import opera
from experiment import (
    METHODS, aggregate, metric, read, sha, source_identity, validate_result,
)
from submit import positions, render_table


def run(phi_dir, old_opera):
    torch.set_num_threads(1)
    torch.manual_seed(517)
    upstream = read(Path(__file__).with_name("upstream.json"))
    assert upstream["phi_modeling_sha256"] == sha(phi_dir / "modeling_phi3_v.py")
    assert upstream["settings"] == decoders.SETTINGS
    source_identity()
    sys.path.insert(0, str(phi_dir.parent))
    import importlib
    phi = importlib.import_module(phi_dir.name + ".modeling_phi3_v")

    cfg = phi.Phi3VConfig(vocab_size=64, hidden_size=24, intermediate_size=32,
                         num_attention_heads=3, num_key_value_heads=3, num_hidden_layers=32,
                         max_position_embeddings=256, original_max_position_embeddings=256,
                         pad_token_id=63, bos_token_id=1, eos_token_id=2, sliding_window=None,
                         attn_implementation="eager")
    model = phi.Phi3VForCausalLM(cfg).eval().to(torch.bfloat16)
    assert type(model.model.layers[-1].self_attn).__name__ == "Phi3Attention"

    class ImageEmbedding(nn.Module):
        def forward(self, input_ids, pixel_values, image_sizes):
            hidden = model.model.embed_tokens(input_ids.clamp_min(0))
            signal = pixel_values.mean(dim=(1, 2, 3, 4)).to(hidden.dtype)[:, None, None]
            return torch.where(input_ids[..., None] < 0, hidden + signal, hidden)

    model.model.vision_embed_tokens = ImageEmbedding()
    data = SimpleNamespace(ids=torch.tensor([[1, -1, -1, 3, 4]]),
                           sizes=torch.tensor([[336, 336]]),
                           pixels=torch.rand(1, 1, 3, 4, 4),
                           weights=torch.tensor([[1.0, 0.01, 3.0, 1.0, 1.0]]))
    from run import load_source, SOURCE
    guidance = load_source("cpu_cast_guidance", SOURCE / "guidance.py")
    dense_opera = load_source("cpu_dense_opera", old_opera)
    with torch.inference_mode(), patch.multiple(decoders, CAP=4, EOS=63), patch.multiple(opera, CAP=4, EOS=63):
        for method in ("VCD", "DoLA"):
            first = decoders.contrast_generate(method, model, data, "cpu-0001")
            second = decoders.contrast_generate(method, model, data, "cpu-0001")
            assert first == second and first[1]["cache_dtype"] == "torch.bfloat16"
            if method == "VCD":
                assert first[1]["noise_rms"] > 0
            else:
                assert sum(first[1]["selected_layers"].values()) == len(first[0])
        arcd_ids, arcd = decoders.arcd_generate(model, [l.self_attn for l in model.model.layers], data,
                                               guidance.ProbCFGLogitsProcessor)
        assert arcd["attention_calls"] == 32 * len(arcd_ids) and arcd["embedding_calls"] == 1
        assert arcd["embedding_delta"] > 0 and arcd["attention_bias"] > 0
    def opera_run(module, cap, eos, penalty):
        steps = []

        def trace_penalty(last, history, visual, prefix):
            steps.append((last.clone(), history.clone()))
            return penalty(last, history, visual, prefix)

        with torch.inference_mode(), patch.multiple(module, CAP=cap, EOS=eos, attention_penalty=trace_penalty):
            ids, trace = module.opera_generate(model, model.model.layers[-1].self_attn, data)
        return ids, trace, steps

    def compare(cap, eos, penalty):
        expected, dense_trace, dense_steps = opera_run(dense_opera, cap, eos, penalty)
        ids, trace, steps = opera_run(opera, cap, eos, penalty)
        assert ids == expected and all(trace[k] == v for k, v in dense_trace.items())
        assert len(steps) == len(dense_steps)
        for (rows, history), (want_rows, want_history) in zip(steps, dense_steps):
            assert torch.equal(rows, want_rows) and torch.equal(history, want_history)
        assert trace["prefix_cache_rows"] == 1 and trace["probe_retained_layers"] == 0
        return ids, trace

    ids, trace = compare(4, 63, opera.attention_penalty)
    assert 1 <= len(ids) <= 4 and trace["probes"] == trace["steps"] * 5 and trace["penalty_steps"] > 0

    def vote(last, history, visual, prefix):
        votes = torch.full((last.shape[0],), 10, device=last.device, dtype=torch.long)
        return torch.zeros_like(last[..., 0]), votes

    with torch.inference_mode():
        # Suppress EOS solely in this forced-rollback check.
        def suppress_eos(_module, _args, out):
            out.logits[..., 1] = -1000
        hook = model.register_forward_hook(suppress_eos)
        try:
            ids, trace = compare(17, 1, vote)
        finally:
            hook.remove()
        assert len(ids) == 17 and trace["rollbacks"] >= 1 and trace["rollback_triggers"] >= trace["rollbacks"]

    # The cache keeps only response states, even when the shared prefix is much larger.
    prefix = tuple(torch.zeros((1, 3, 1024, 8), dtype=torch.bfloat16) for _ in range(2))
    new = tuple(torch.ones((5, 3, 1, 8), dtype=torch.bfloat16) for _ in range(2))
    for retain in (True, False):
        cache = opera.SharedPrefixCache((prefix,), (), retain)
        combined = cache.update(*new, 0)
        assert cache.get_seq_length() == 1024 and len(cache.updated) == int(retain)
        assert all(torch.equal(t, torch.cat((p.expand(5, -1, -1, -1), n), dim=-2))
                   for t, p, n in zip(combined, prefix, new))
        if retain:
            assert all(t.shape[-2] == 1 for t in cache.updated[0])

    assert metric("None.", "no", "CLOSED") == 1
    assert metric("kidney", "left kidney", "OPEN") == 0.5
    rows = [{"image_sha256": f"img-{i // 2}", "answer_type": typ,
             "scores": {m: (0.5 if m == "CAST" else 1.0) for m in METHODS}}
            for i in range(12) for typ in ("CLOSED", "OPEN")]
    summary = aggregate(rows)
    for stat in summary.values():
        assert stat["scores"]["CAST"] == 50 and stat["baseline_minus_cast"]["VCD"]["ci95_pp"] == [50, 50]
    report = dict(scores=summary, conditions=decoders.SETTINGS, cohort={"reused_cast": 12})
    assert "+50.00" in render_table(report)
    jobs = [(m, f"id_{i}") for m in METHODS for i in range(12)]
    split = positions(jobs, 4)
    assert len(split) == 4 and sorted(sum(split, [])) == sorted(jobs)
    example = {"method": "VCD", "sample_id": "sid", "ids": [3, 32000], "prediction": ""}
    validate_result(example, "VCD", "sid")
    example["ids"] = [32000, 3]
    try:
        validate_result(example, "VCD", "sid")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Internal EOS passed validation")
    print("CPU_CHECK_PASS: OPERA dense/cache attention and token parity, rollback, VCD, DoLA, ARCD, scoring")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
