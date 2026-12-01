"""OPERA beam search adapted from shikiw/OPERA e1bb763 (MIT)."""
import copy

import torch
from transformers.cache_utils import Cache
from transformers.generation.beam_search import BeamHypotheses, BeamSearchScorer

from decoders import CAP, EOS, forward


def beam_scorer(beams, device, prefix, legacy_length):
    scorer = BeamSearchScorer(batch_size=1, num_beams=beams, device=device,
                              length_penalty=1.0, max_length=prefix + CAP)
    if legacy_length:
        scorer._beam_hyps = [OriginalLengthHypotheses(beams, 1.0, False, prefix + CAP)]
    return scorer


class OriginalLengthHypotheses(BeamHypotheses):
    # OPERA 4.29.2 normalizes an EOS hypothesis by its saved IDs, before EOS.
    def add(self, hyp, sum_logprobs, beam_indices=None, generated_len=None):
        return super().add(hyp, sum_logprobs, beam_indices)


class SharedPrefixCache(Cache):
    """Keep one image prefix and per-beam response KV. Materialize one layer at a time."""

    def __init__(self, prefix, suffix, retain):
        self.prefix = prefix
        self.suffix = suffix
        self.retain = retain
        self.updated = []
        self._seen_tokens = self.prefix[0][0].shape[-2]
        if suffix:
            self._seen_tokens += suffix[0][0].shape[-2]

    def get_seq_length(self, layer_idx=0):
        return self._seen_tokens

    def get_max_length(self):
        return None

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        generated = (key_states, value_states)
        if self.suffix:
            generated = tuple(torch.cat((previous, new), dim=-2)
                              for previous, new in zip(self.suffix[layer_idx], generated))
        if self.retain:
            assert layer_idx == len(self.updated)
            self.updated.append(generated)
        batch = key_states.shape[0]
        return tuple(torch.cat((shared.expand(batch, -1, -1, -1), new), dim=-2)
                     for shared, new in zip(self.prefix[layer_idx], generated))


def attention_penalty(last, history, visual, prefix_length, *, scale=50.0):
    """Head-max rows are sufficient for the official row-normalized response window."""
    normalized = last / last.sum(-1, keepdim=True)
    local_row = normalized[..., prefix_length:]
    length = local_row.shape[-1]
    assert length == history.shape[-1] + 1
    prior = torch.nn.functional.pad(history, (0, 1))
    prior = prior[:, None].expand(-1, last.shape[1], -1, -1)
    local = torch.cat((prior, local_row.unsqueeze(-2)), dim=-2) * scale
    columns = torch.stack([(1e-7 * local[..., j:, j].prod(-1)).to(torch.float16)
                           for j in range(length)], dim=-1)
    values, positions = columns.max(-1)
    assert torch.isfinite(values).all() and torch.isfinite(normalized).all()
    penalty = -normalized[..., :prefix_length][..., visual].sum(-1) if length <= 10 else values
    return penalty, positions.mode(-1).values


def prune_rejections(rejections, position, length, window):
    # OPERA clears the following position and the tail of its fixed buffer.
    tail = window - (length - position - 1)
    for key in tuple(rejections):
        if key == position + 1 or key >= tail:
            del rejections[key]


def opera_generate(model, layer, data, settings=None):
    if settings is None:
        from decoders import SETTINGS
        settings = SETTINGS["OPERA"]
    beams, candidates, scale, threshold, weight = (
        settings[k] for k in ("beams", "candidates", "scale", "threshold", "penalty"))
    device = model.device
    prompt = data.ids.to(device)
    prefix = prompt.shape[-1]
    visual = prompt[0] < 0
    assert visual.any()
    pixels, sizes = data.pixels.to(device), data.sizes.to(device)
    captured = None

    def request_attention(_module, args, kwargs):
        return args, {**kwargs, "output_attentions": True}

    def capture(_module, _args, output):
        nonlocal captured
        assert output[1] is not None
        captured = output[1].amax(dim=1)

    before = layer.register_forward_pre_hook(request_attention, with_kwargs=True)
    after = layer.register_forward_hook(capture)

    def expand(tensor):
        return tensor.expand(beams, *tensor.shape[1:]).contiguous()

    def step(ids, suffix, *, retain=True):
        nonlocal captured
        captured = None
        cache = SharedPrefixCache(initial_cache, suffix, retain)
        inputs = model.prepare_inputs_for_generation(
            ids, past_key_values=cache, attention_mask=torch.ones_like(ids), use_cache=True)
        assert inputs["past_key_values"] is cache
        assert inputs["input_ids"].shape[-1] == ids.shape[-1] - cache.get_seq_length()
        result = model(**inputs, return_dict=True)
        assert captured is not None and result.past_key_values is cache
        assert len(cache.updated) == (len(initial_cache) if retain else 0)
        return result.logits[:, -1], tuple(cache.updated), captured

    legacy_length = settings.get("beam_length") == "prompt_and_answer_without_eos"
    scorer_prefix = 0 if legacy_length else prefix
    official_rejections = settings.get("rejection_history") == "official"
    trace = dict(beams=beams, candidates=candidates, scale=scale, threshold=threshold,
                 beam_length=settings.get("beam_length", "answer"),
                 penalty=weight, steps=0, probes=0, penalty_steps=0,
                 retrospection_checks=0, rollback_triggers=0, rollbacks=0,
                 image_penalty_steps=0, response_penalty_steps=0,
                 cache_policy="shared_prefix_suffix_only", prefix_tokens=prefix,
                 prefix_cache_rows=1, probe_retained_layers=0)
    if official_rejections:
        trace.update(rejection_history="official", rollback_events=[])
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result = forward(model, prompt, pixels, sizes)
        initial_logits = expand(result.logits[:, -1])
        initial_cache = result.past_key_values
        assert captured is not None and initial_cache[0][0].dtype == torch.bfloat16
        assert all(t.shape[0] == 1 for pair in initial_cache for t in pair)
        trace["attention_dtype"] = str(captured.dtype)
        trace["prefix_cache_bytes"] = sum(t.numel() * t.element_size() for pair in initial_cache for t in pair)
        del result
        captured = None
        prompt = expand(prompt)
        scorer = beam_scorer(beams, device, prefix, legacy_length)
        ids, past = prompt, ()
        beam_scores = torch.zeros(beams, device=device)
        beam_scores[1:] = -1e9
        history = torch.empty((beams, 0, 0), device=device, dtype=model.dtype)
        votes, snapshots, attempts, rejections = [], [], {}, {}
        previous_picks = None
        while True:
            length = ids.shape[-1] - prefix
            assert len(snapshots) == length and len(votes) == length
            if length:
                logits, current_cache, rows = step(ids, past)
                latest = rows[:, -1:, :] / rows[:, -1:, :].sum(-1, keepdim=True)
                history = torch.cat((torch.nn.functional.pad(history, (0, 1)), latest[..., prefix:]), dim=-2)
            else:
                logits, current_cache = initial_logits, ()
            assert not current_cache or current_cache[0][0].shape[-2] == length
            candidate_scores, candidate_ids = logits.topk(candidates, dim=-1)
            candidate_rows = []
            for column in range(candidates):
                proposed = torch.cat((ids, candidate_ids[:, column:column + 1]), -1)
                probe = step(proposed, current_cache, retain=False)
                candidate_rows.append(probe[2][:, -1])
                del probe
            penalty, local_votes = attention_penalty(
                torch.stack(candidate_rows, dim=1), history, visual, prefix, scale=scale)
            adjusted = candidate_scores - weight * penalty.to(candidate_scores.dtype)
            assert torch.isfinite(adjusted).all()
            trace["steps"] += 1
            trace["probes"] += candidates
            trace["penalty_steps"] += int(not torch.equal(candidate_scores, adjusted))
            key = "image_penalty_steps" if length < 10 else "response_penalty_steps"
            trace[key] += 1
            trace["retrospection_checks"] += 1
            votes.append(local_votes)
            snapshots.append((ids, copy.deepcopy(scorer), beam_scores, history, previous_picks))
            # Official vote across candidates then beams, with an overlap count per beam.
            loc = int(local_votes.mode().values)
            agree = bool(((torch.stack(votes, dim=-1) == loc).sum(-1) > threshold).all())
            rewind = None
            if agree and loc >= 10:
                trace["rollback_triggers"] += 1
                pos = loc + 1
                if attempts.get(pos, 0) >= candidates:
                    pos -= 1
                if attempts.get(pos, 0) < candidates and pos < length:
                    rewind = pos
            if rewind is None:
                logits = torch.full_like(logits, -999.0).scatter(-1, candidate_ids, adjusted)
            else:
                attempts[rewind] = attempts.get(rewind, 0) + 1
                reject = snapshots[rewind + 1][-1]
                assert reject is not None
                if official_rejections:
                    prune_rejections(rejections, rewind, length, settings["window"])
                    trace["rollback_events"].append([length, rewind, rewind in rejections])
                else:
                    rejections = {k: v for k, v in rejections.items() if k <= rewind}
                rejections[rewind] = torch.cat((rejections.get(rewind, reject[:0]), reject))
                ids, scorer, beam_scores, history, _ = snapshots[rewind]
                # Replay the surviving response from an immutable Phi image-prefix cache.
                if legacy_length:
                    _, restored, _ = step(ids[:, :-1], ())
                    rebuilt, current_cache, _ = step(ids, restored)
                    del restored
                else:
                    rebuilt, current_cache, _ = step(ids, ())
                logits = rebuilt - (999.0 + rebuilt.amin(-1, keepdim=True))
                logits = logits.flatten().scatter(0, rejections[rewind], -999.0).reshape_as(rebuilt)
                del snapshots[rewind + 1:]
                del votes[rewind + 1:]
                trace["rollbacks"] += 1
            width = logits.shape[-1]
            combined = logits.log_softmax(-1) + beam_scores[:, None]
            scores, picks = combined.reshape(1, -1).topk(2 * beams)
            indices, tokens = picks // width, picks % width
            selected = scorer.process(ids, scores, tokens, indices, pad_token_id=EOS,
                                      eos_token_id=[EOS], decoder_prompt_len=scorer_prefix)
            beam_scores = selected["next_beam_scores"]
            beam_idx = selected["next_beam_indices"]
            beam_tokens = selected["next_beam_tokens"]
            previous_picks = beam_idx * width + beam_tokens
            ids = torch.cat((ids[beam_idx], beam_tokens[:, None]), dim=-1)
            past = model._reorder_cache(current_cache, beam_idx)
            history = history[beam_idx]
            if scorer.is_done or ids.shape[-1] >= prefix + CAP:
                result = scorer.finalize(ids, beam_scores, tokens, indices, max_length=prefix + CAP,
                                         pad_token_id=EOS, eos_token_id=[EOS], decoder_prompt_len=scorer_prefix)
                if device.type == "cuda":
                    trace["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    trace["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                return result["sequences"][0, prefix:].tolist(), trace
    finally:
        before.remove()
        after.remove()
