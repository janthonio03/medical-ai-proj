from __future__ import annotations

import math

import torch

from spatial import decoder_key_bias, require


def flash_attn_func(q, k, v, dropout=0.0, softmax_scale=None, causal=True):
    # Dense CPU reference stands in for the kernel. It uses FA2's bottom-right causal alignment.
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    scores = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-1, -2)
    scores *= scale
    if causal:
        q_pos = torch.arange(k.shape[1] - q.shape[1], k.shape[1])
        k_pos = torch.arange(k.shape[1])
        scores.masked_fill_(q_pos[:, None] < k_pos[None, :], -math.inf)
    return (scores.softmax(dim=-1) @ v.float().transpose(1, 2)).transpose(1, 2).to(q.dtype)


class FakePhi:
    def __init__(self, index):
        self.layer_idx = index

    def _flash_attention_forward(self, q, k, v, attention_mask, query_length,
                                 dropout=0.0, softmax_scale=None, use_sliding_windows=False):
        return flash_attn_func(q, k, v, dropout, softmax_scale=softmax_scale)


def run(augment, reference):
    torch.manual_seed(102)
    q, k, v = [torch.randn(2, 7, 4, 96, dtype=torch.bfloat16) for _ in range(3)]
    layers = [FakePhi(0), FakePhi(1)]
    original = flash_attn_func
    weights = torch.tensor([[1.0, 0.01, 3.0, 3.0, 1.0, 0.01]])
    controls = {}
    for mode in ("native", "split", "augmented_neutral", "weighted"):
        outputs = []
        received_weights = []
        kernel_mode = "weighted" if mode == "augmented_neutral" else mode
        key_weights = torch.ones_like(weights) if mode == "augmented_neutral" else weights

        def record_augment(query, keys, values, applied_weights):
            received_weights.append(applied_weights.clone())
            return augment(query, keys, values, applied_weights)

        with decoder_key_bias(layers, key_weights, 3, kernel_mode, (record_augment, reference)) as audit:
            for query, keys, values in ((q[:, :6], k[:, :6], v[:, :6]), (q[:, -1:], k, v)):
                for layer in layers:
                    outputs.append(layer._flash_attention_forward(
                        query, keys, values, None, query.shape[1]))
            receipt = audit()
        require(receipt["kernel_calls"] == (4 if mode == "native" else 8), "Incorrect layer/row call count")
        require(receipt["query_key_lengths"] == [[6, 6], [1, 7]], "Incorrect cache alignment")
        require(all("_flash_attention_forward" not in vars(layer) for layer in layers)
                and flash_attn_func is original, "Temporary hooks leaked")
        controls[mode] = outputs
        if kernel_mode == "weighted":
            expected = [key_weights] * 2 + [torch.cat((key_weights, key_weights.new_ones((1, 1))), dim=1)] * 2
            require(len(received_weights) == len(expected) and
                    all(torch.equal(actual, target) for actual, target in zip(received_weights, expected)),
                    "Prefill weights or generated-key neutrality changed")
        else:
            require(not received_weights, "Native-width path unexpectedly augmented Q/K")
        if mode == "weighted":
            for ref in receipt["first_layer_attention_reference"].values():
                error = ref["actual_fa2_vs_explicit_fp32"]
                require(error["max_abs"] <= 0.08 and error["mean_abs"] <= 0.015 and
                        ref["roi_mass_after"] < ref["roi_mass_before"], "Bias differs from FP32 reference")
    require(all(torch.allclose(left.float(), right.float(), atol=0.008, rtol=0.006)
                for left, right in zip(controls["native"], controls["split"])),
            "Neutral kernel split exceeds BF16 numerical tolerance")
    require(all(torch.equal(left[:1], right[:1]) and not torch.equal(left[1:], right[1:])
                for left, right in zip(controls["augmented_neutral"], controls["weighted"])),
            "Weighted attention changed the wrong branch")
    try:
        with decoder_key_bias(layers, weights, 3, "weighted", (augment, reference)):
            layers[0]._flash_attention_forward(q[:, :6], k[:, :6], v[:, :6], torch.ones(2, 6), 6)
    except RuntimeError as error:
        require("unpadded" in str(error), "Wrong failure on padded input")
    else:
        raise RuntimeError("Unexpectedly accepted padded input")
    require(all("_flash_attention_forward" not in vars(layer) for layer in layers)
            and flash_attn_func is original, "Hooks leaked on failure")
    print("SPATIAL_BATCHED_CPU_SELFTEST_PASS")
