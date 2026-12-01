from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
import math
from types import MethodType

import torch


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def decoder_key_bias(layers, prefix_weights, max_new_tokens, mode, reference):
    """Wrap only decoder FA2, downstream of Phi projection, RoPE, and KV cache."""
    require(mode in {"native", "split", "weighted"}, "Unknown attention mode")
    require(prefix_weights.ndim == 2 and prefix_weights.shape[0] == 1 and
            prefix_weights.dtype == torch.float32 and
            bool(torch.isfinite(prefix_weights).all()) and bool((prefix_weights > 0).all()),
            "Expected one positive FP32 key-weight row")
    augment, last_query_reference = reference
    prefix_length = prefix_weights.shape[1]
    weights = torch.cat((prefix_weights, prefix_weights.new_ones((1, max_new_tokens))), dim=1)
    calls = Counter()
    references = {}
    qk_steps = []
    active_call = None

    def wrapper(original, index):
        def forward(self, q, k, v, attention_mask, query_length, dropout=0.0,
                    softmax_scale=None, use_sliding_windows=False):
            nonlocal active_call
            q_length, key_length = q.shape[1], k.shape[1]
            require(q.shape[0] == k.shape[0] == v.shape[0] == 2 and
                    q.shape[-1] == k.shape[-1] == v.shape[-1] == 96 and
                    q.dtype == k.dtype == v.dtype == torch.bfloat16,
                    "Expected a batched two-row Phi BF16 QKV")
            step = key_length - prefix_length
            require(0 <= step < max_new_tokens and
                    q_length == query_length == (prefix_length if step == 0 else 1) and
                    attention_mask is None and not use_sliding_windows and dropout == 0.0,
                    "Expected unpadded, full causal cached Phi generation")
            require(softmax_scale is None or math.isclose(softmax_scale, 96 ** -0.5),
                    "Unexpected native attention scale")
            if index == 0:
                require(step == len(qk_steps), "Nonsequential prefill/decode cache")
                qk_steps.append([q_length, key_length])
            require(step == len(qk_steps) - 1, "Decoder cache length differs within step")

            def attend(label, query, key, value, scale):
                nonlocal active_call
                active_call = (label, index, step)
                try:
                    return original(query, key, value, None, query_length, dropout=dropout,
                                    softmax_scale=scale, use_sliding_windows=False)
                finally:
                    active_call = None

            if mode == "native":
                return attend("native", q, k, v, softmax_scale)
            cond = attend("conditional", q[:1], k[:1], v[:1], softmax_scale)
            uq, uk, uv = q[1:], k[1:], v[1:]
            if mode == "split":
                uncond = attend("unconditional", uq, uk, uv, softmax_scale)
            else:
                current_weights = weights[:, :key_length]
                qb, kb, vb = augment(uq, uk, uv, current_weights)
                out = attend("unconditional", qb, kb, vb, 104 ** -0.5)
                require(out.shape[-1] == 104, "Augmented attention output width differs")
                uncond = out[..., :96]
                if index == 0 and step in (0, 1):
                    references[str(step)] = last_query_reference(uq, uk, uv, current_weights, uncond)
            return torch.cat((cond, uncond), dim=0)
        return forward

    globals_ = type(layers[0])._flash_attention_forward.__globals__
    require(all(type(layer)._flash_attention_forward.__globals__ is globals_ for layer in layers),
            "Phi decoder attention globals differ")
    native_kernel = globals_["flash_attn_func"]

    def track_kernel(q, k, v, *args, **kwargs):
        if active_call is not None:
            label, index, step = active_call
            calls[(label, index, step, q.shape[-1], q.shape[0])] += 1
        return native_kernel(q, k, v, *args, **kwargs)

    def evidence():
        expected = ([("native", 96, 2)] if mode == "native" else
                    [("conditional", 96, 1), ("unconditional", 104 if mode == "weighted" else 96, 1)])
        expected_calls = Counter((label, layer.layer_idx, step, width, batch)
                                 for label, width, batch in expected
                                 for layer in layers for step in range(len(qk_steps)))
        require(bool(qk_steps) and calls == expected_calls, "Actual decoder FA2 calls differ")
        return {"kernel": "flash_attn_func", "kernel_calls": sum(calls.values()),
                "kernel_paths": expected, "query_key_lengths": qk_steps,
                "first_layer_attention_reference": references}

    with ExitStack() as stack:
        globals_["flash_attn_func"] = track_kernel
        stack.callback(globals_.__setitem__, "flash_attn_func", native_kernel)
        for layer in layers:
            original = layer._flash_attention_forward
            if "_flash_attention_forward" in vars(layer):
                stack.callback(setattr, layer, "_flash_attention_forward", original)
            else:
                stack.callback(delattr, layer, "_flash_attention_forward")
            layer._flash_attention_forward = MethodType(wrapper(original, layer.layer_idx), layer)
        yield evidence


def spatial_generate(model, layers, api, data, baseline, runtime, scope, max_new_tokens=16):
    ids = data.ids.cuda()
    weight_field = {"visual": "weights", "public_prompt": "public"}.get(scope)
    prefix_weights = (getattr(data, weight_field) if weight_field else
                      torch.ones_like(data.weights)).cuda()
    mode = {"native": "native", "split": "split", "augmented_neutral": "weighted",
            "visual": "weighted", "public_prompt": "weighted"}[scope]
    require(prefix_weights.shape == ids.shape, "Prefix key weights and token IDs differ")
    trace = baseline.CFGTrace(api.guidance, temporal=False)
    positions = []
    score_rows = []

    def check_native_positions(module, args, kwargs):
        mask, pos = kwargs["attention_mask"], kwargs["position_ids"]
        require(mask.shape[0] == 2 and bool((mask == 1).all()),
                "Unexpected padding or nonbinary generation mask")
        expected = torch.arange(mask.shape[1], device=pos.device)[-pos.shape[1]:].expand_as(pos)
        require(torch.equal(pos, expected), "Native generation positions are not shared ordinary positions")
        positions.append([mask.shape[1], pos.shape[1], int(pos[0, -1])])

    def cfg(input_ids, scores):
        require(scores.shape[0] == input_ids.shape[0] == 2 and torch.equal(input_ids[0], input_ids[1]),
                "CFG branch token histories differ")
        if mode == "native":
            require(torch.equal(scores[0], scores[1]), "Native neutral branches disagree")
        require(bool(torch.isfinite(scores).all()), "Nonfinite branch logits")
        score_rows.append({"conditional_sha256": baseline.tensor_sha(scores[0]),
                           "unconditional_sha256": baseline.tensor_sha(scores[1]),
                           "branch_max_abs": float((scores[0].float() - scores[1].float()).abs().max())})
        return trace(input_ids, scores)

    handle = model.model.register_forward_pre_hook(check_native_positions, with_kwargs=True)
    try:
        with runtime.RopeProbe(layers) as rope, decoder_key_bias(
                layers, prefix_weights, max_new_tokens, mode,
                (api.v.augment, api.v.last_query_fp32_reference)) as audit, torch.inference_mode():
            output = model.generate(
                input_ids=ids.repeat(2, 1), attention_mask=torch.ones_like(ids).repeat(2, 1),
                pixel_values=data.pixels.cuda().repeat(2, 1, 1, 1, 1),
                image_sizes=data.sizes.cuda().repeat(2, 1),
                logits_processor=[cfg], eos_token_id=32000, max_new_tokens=max_new_tokens,
                num_beams=1, do_sample=False, use_cache=True)
            fa2 = audit()
            rope_receipt = rope.summary()
    finally:
        handle.remove()

    rows = output[:, ids.shape[1]:].tolist()
    generated = rows[0]
    require(rows[0] == rows[1] and 1 <= len(generated) <= max_new_tokens and
            32000 not in generated[:-1] and (generated[-1] == 32000 or len(generated) == max_new_tokens),
            "CFG token or EOS contract differs")
    require([item["final_argmax"] for item in trace.rows] == generated and
            len(score_rows) == len(positions) == len(fa2["query_key_lengths"]) == len(generated),
            "CFG/position/attention trace and generated token counts differ")
    require(rope_receipt["factors"] == ["short"] and rope_receipt["calls"] == len(generated),
            "Observed RoPE differs from the B2 common-position reference")
    references = fa2["first_layer_attention_reference"]
    if mode == "weighted":
        require(set(references) == {str(step) for step in range(min(2, len(generated)))},
                "First-layer numerical evidence missing")
    for ref in references.values():
        error = ref["actual_fa2_vs_explicit_fp32"]
        require(error["max_abs"] <= 0.08 and error["mean_abs"] <= 0.015,
                "Weighted FA2 exceeds frozen layer-reference tolerances")
        if weight_field and data.evidence["roi_visual_tokens"]:
            require(ref["roi_mass_after"] < ref["roi_mass_before"], "ROI attention mass did not decrease")
    return {"scope": scope, "generated_ids": generated, "positions": positions,
            "first_layer_rope": rope_receipt, "FA2": fa2, "branch_logits": score_rows,
            "initial_key_weight_counts": {str(w): int((prefix_weights == w).sum()) for w in (0.01, 1.0, 3.0)}}
