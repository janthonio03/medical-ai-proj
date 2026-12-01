"""Phi ports of the pinned VCD, DoLa, and ARCD generation code."""
import hashlib
import math
from contextlib import contextmanager
from collections import Counter

import torch
from torch.nn import functional as F

EOS = 32000
CAP = 256
DOLA_LAYERS = tuple(range(16, 32, 2))
SETTINGS = {
    "VCD": dict(backend="flash_attention_2", dtype="bfloat16", alpha=1.0, beta=0.1,
                noise_step=500, sample=True, temperature=1.0, top_p=1.0, top_k=None, seed=42),
    "DoLA": dict(backend="flash_attention_2", dtype="bfloat16", layers=list(DOLA_LAYERS), mature=32,
                 relative_top=0.1, repetition_penalty=1.2, sample=False),
    "OPERA": dict(backend="eager", dtype="bfloat16", beams=5, candidates=5, scale=50.0,
                  threshold=15, penalty=1.0, window=512, sample=False, length_penalty=1.0),
    "ARCD": dict(backend="eager", dtype="bfloat16", alpha=0.01, beta=3.0, cfg=1.5, sample=False,
                 roi="frozen Draft"),
    "CAST": dict(backend="flash_attention_2", dtype="bfloat16", visual=True, temporal=False,
                 cfg=1.5, sample=False, roi="frozen Draft"),
}


def case_seed(sample_id, stream):
    material = f"42/{sample_id}/{stream}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") & ((1 << 63) - 1)


def noise_image(pixels, seed, noise_step=500):
    # Official VCD sigmoid schedule on processor-normalized float32 pixels.
    steps = torch.sigmoid(torch.linspace(-6, 6, 1000, device="cpu", dtype=torch.float32))
    alpha_bar = (1 - (steps * (0.005 - 0.00001) + 0.00001)).cumprod(0)[noise_step]
    noise = torch.randn(pixels.shape, generator=torch.Generator().manual_seed(seed), dtype=pixels.dtype)
    return alpha_bar.sqrt() * pixels + (1 - alpha_bar).sqrt() * noise


def vcd_scores(clean, noisy, alpha=1.0, beta=0.1):
    keep = clean >= clean.amax(-1, keepdim=True) + math.log(beta)
    return ((1 + alpha) * clean - alpha * noisy).masked_fill(~keep, -torch.inf), keep


def dola_scores(mature, premature, layers=DOLA_LAYERS):
    # Match the official code's KL direction and mean over the vocabulary.
    final = F.log_softmax(mature, dim=-1)
    bases = F.log_softmax(premature, dim=-1)
    mixture = (F.softmax(mature, dim=-1).unsqueeze(0) + F.softmax(premature, dim=-1)) * 0.5
    js = (F.kl_div(final.unsqueeze(0), mixture, reduction="none").mean(-1)
          + F.kl_div(bases, mixture, reduction="none").mean(-1)) * 0.5
    selected = int(js.mean(-1).argmax())
    keep = final >= final.amax(-1, keepdim=True) + math.log(0.1)
    return (final - bases[selected]).masked_fill(~keep, -torch.inf), layers[selected], keep


def forward(model, ids, pixels, sizes, past=None, hidden=False):
    # Tuples are immutable snapshots. Phi constructs a fresh DynamicCache internally.
    mask = torch.ones_like(ids)
    args = model.prepare_inputs_for_generation(
        ids, attention_mask=mask, past_key_values=past, use_cache=True,
        pixel_values=pixels if past is None else None, image_sizes=sizes if past is None else None)
    assert args["input_ids"].shape[-1] == (ids.shape[-1] if past is None else ids.shape[-1] - past[0][0].shape[-2])
    output = model(**args, return_dict=True, output_hidden_states=hidden)
    assert isinstance(output.past_key_values, tuple)
    assert output.past_key_values[0][0].shape[-2] == ids.shape[-1]
    return output


def contrast_generate(method, model, data, sample_id, settings=None):
    settings = SETTINGS[method] if settings is None else settings
    if method == "VCD":
        alpha, beta, noise_step = (settings[k] for k in ("alpha", "beta", "noise_step"))
    else:
        layers = settings["layers"]
    dev = model.device
    ids, sizes = data.ids.to(dev), data.sizes.to(dev)
    pixels = data.pixels.to(dev)
    generated, filtered, changed = [], 0, 0
    selected_layers = Counter()
    if method == "VCD":
        noise_seed, sample_seed = (case_seed(sample_id, s) for s in ("noise", "sample"))
        rng = torch.Generator(device=dev).manual_seed(sample_seed)
        noisy = noise_image(data.pixels, noise_seed, noise_step).to(dev)
        noise_rms = float((noisy - pixels).square().mean().sqrt())
        assert noise_rms > 0
        pixels = torch.cat((pixels, noisy))
        ids, sizes = ids.repeat(2, 1), sizes.repeat(2, 1)
    past = None
    for _ in range(CAP):
        out = forward(model, ids, pixels, sizes, past, hidden=method == "DoLA")
        past = out.past_key_values
        assert len(past) == 32 and past[0][0].dtype == torch.bfloat16
        clean = out.logits[:1, -1, :]
        assert torch.isfinite(clean).all()
        if method == "VCD":
            perturbed = out.logits[1:, -1, :]
            changed += int(not torch.equal(clean, perturbed))
            scores, keep = vcd_scores(clean, perturbed, alpha, beta)
            token = torch.multinomial(scores.softmax(-1), 1, generator=rng)
        else:
            early = torch.stack([model.lm_head(out.hidden_states[i][:, -1, :]).float()
                                 for i in layers])
            scores, layer, keep = dola_scores(clean, early, layers)
            selected_layers[layer] += 1
            changed += int(not torch.equal(clean, early[layers.index(layer)]))
            # Match HF repetition penalty once per ID. Phi uses negative visual placeholders.
            previous = ids[0].unique()
            previous = previous[previous >= 0]
            values = scores[:, previous]
            scores[:, previous] = torch.where(values < 0, values * 1.2, values / 1.2)
            token = scores.argmax(-1, keepdim=True)
        assert torch.isfinite(scores[keep]).all()
        filtered += int((~keep).any())
        value = int(token.item())
        generated.append(value)
        if value == EOS:
            break
        ids = torch.cat((ids, token.expand(ids.shape[0], 1)), dim=-1)
    receipt = dict(steps=len(generated), filtered_steps=filtered, contrast_steps=changed,
                   cache_dtype=str(past[0][0].dtype), logits_dtype=str(clean.dtype))
    if method == "VCD":
        receipt.update(noise_rms=noise_rms, noise_seed=noise_seed, sample_seed=sample_seed,
                       alpha=alpha, beta=beta, noise_step=noise_step)
    else:
        receipt.update(layers=list(layers), selected_layers={str(k): v for k, v in selected_layers.items()})
    return generated, receipt


@contextmanager
def arcd_hooks(model, layers, roi, *, additive_attention=True):
    trace = dict(roi_tokens=int(roi.sum()), embedding_calls=0, attention_calls=0,
                 embedding_delta=0.0, attention_bias=0.0)
    handles = []

    def embedding(_module, _args, output):
        if output.shape[1] != roi.numel():
            return output
        assert output.shape[0] == 2
        masked = output[1, roi]
        if masked.numel():
            trace["embedding_delta"] = float((masked - masked * 0.01).abs().max())
        trace["embedding_calls"] += 1
        scale = torch.where(roi, output.new_tensor(0.01), output.new_tensor(1.0))
        return torch.cat((output[:1], output[1:] * scale[None, :, None]))

    def attention(_module, args, kwargs):
        mask = kwargs["attention_mask"]
        assert mask.ndim == 4 and mask.shape[0] == 2 and mask.shape[-1] >= roi.numel()
        keys = F.pad(roi.to(mask.dtype), (0, mask.shape[-1] - roi.numel()))
        bias = keys[None, None, None, :] * math.log(3.0)
        trace["attention_calls"] += 1
        if trace["attention_calls"] == 1:
            trace["attention_bias"] = float(bias.max())
        return args, {**kwargs, "attention_mask": torch.cat((mask[:1] + bias, mask[1:]))}

    try:
        handles.append(model.model.vision_embed_tokens.register_forward_hook(embedding))
        if additive_attention:
            handles.extend(layer.register_forward_pre_hook(attention, with_kwargs=True) for layer in layers)
        yield trace
    finally:
        for handle in handles:
            handle.remove()


def arcd_generate(model, layers, data, cfg_class, *, additive_attention=True):
    from transformers import LogitsProcessorList

    ids = data.ids.to(model.device).repeat(2, 1)
    roi = (data.weights[0] == 0.01).to(model.device)
    native_cfg = cfg_class(1.5, use_log=True)
    cfg_trace = dict(cfg_steps=0, contrast_steps=0)

    def cfg(input_ids, scores):
        cfg_trace["cfg_steps"] += 1
        cfg_trace["contrast_steps"] += int(not torch.equal(scores[0], scores[1]))
        return native_cfg(input_ids, scores)

    with arcd_hooks(model, layers, roi, additive_attention=additive_attention) as trace:
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            pixel_values=data.pixels.to(model.device).repeat(2, 1, 1, 1, 1),
            image_sizes=data.sizes.to(model.device).repeat(2, 1),
            eos_token_id=EOS, pad_token_id=EOS, max_new_tokens=CAP,
            num_beams=1, do_sample=False, use_cache=True, logits_processor=LogitsProcessorList([cfg]))
    rows = output[:, ids.shape[-1]:].tolist()
    assert rows[0] == rows[1] and trace["embedding_calls"] == 1
    return rows[0], {**trace, **cfg_trace}
