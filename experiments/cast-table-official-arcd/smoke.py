"""Read-only Python profiling of the official CLI, for the smoke run only."""
from collections import Counter
import inspect
from pathlib import Path
import runpy
import sys

from audit import file_hash, require, write
from prepare import PROCESSOR, official_identity, tensor_hash


def record_embedding(calls, evidence, mask, before, after):
    calls['_embedding_hook'] += 1
    if before.shape[1] != mask.numel():
        return
    calls['embedding_applications'] += 1
    if mask.any():
        evidence['embedding_max_delta'] = float((before[1, mask] - after[1, mask]).abs().max())


def generation_failures(cases):
    failures = []
    if not cases:
        return ['no cases observed']
    if not any(row.get('embedding_max_delta', 0.0) > 0 for row in cases):
        failures.append('no nonzero embedding attenuation observed')
    for index, row in enumerate(cases):
        calls = row['calls']
        n = len(row['ids'])
        checks = {
            'token count': 1 <= n <= 256,
            'branch equality': row['branch_equal'],
            'CFG calls and scale': calls.get('cfg') == n and row.get('cfg_scale') == 1.5,
            'embedding callbacks': calls.get('_embedding_hook') == n,
            'embedding applications': calls.get('embedding_applications') == 1,
            'no attention hook': not calls.get('_attention_hook'),
            'FA2 kernels': any(calls.get(k, 0) > 0 for k in ('flash_attn_func', 'flash_attn_varlen_func')),
        }
        failures.extend(f'case {index}: {name}' for name, passed in checks.items() if not passed)
    return failures


def observe(receipt, official, argv):
    source = official_identity(official.parent)
    hook_names = {'_embedding_hook', '_attention_hook'}
    runtime, traced = {}, []
    calls = Counter()
    evidence = {}
    targets = {'evaluate', 'batch_decode', '__call__', 'flash_attn_func',
               'flash_attn_varlen_func', *hook_names}

    def profile(frame, event, result):
        name = frame.f_code.co_name
        if name not in targets:
            return
        module = frame.f_globals.get('__name__', '')
        parent = frame.f_back
        local = frame.f_locals
        if name == 'evaluate' and event == 'call' and frame.f_code.co_filename == str(official):
            model, processor, args = (local[k] for k in ('model', 'processor', 'args'))
            layers = [layer for layer in model.modules() if type(layer).__name__ in
                      ('Phi3Attention', 'Phi3FlashAttention2', 'Phi3SdpaAttention')]
            embed = [layer for layer in model.modules() if type(layer).__name__ == 'Phi3ImageEmbedding']
            proc_path = Path(inspect.getfile(type(processor)))
            from importlib.metadata import version
            import torch
            runtime.update(
                processor_path=str(proc_path), processor_sha256=file_hash(proc_path),
                crops=processor.image_processor.num_crops, dtype=str(model.dtype),
                version={k:version(k) for k in ('torch', 'torchvision', 'transformers', 'flash-attn', 'peft',
                                                 'accelerate', 'numpy', 'Pillow')},
                gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                device=str(model.device), cuda=torch.version.cuda,
                attention_classes=Counter(type(layer).__name__ for layer in layers),
                model_source_sha256=file_hash(Path(inspect.getfile(type(layers[0])))),
                vision_attention_classes=Counter(type(layer.self_attn).__name__ for layer in
                    embed[0].img_processor.vision_model.encoder.layers),
                backend=model.config._attn_implementation,
                embedding_hooks=sum(func.__name__ == '_embedding_hook'
                                    for layer in embed for func in layer._forward_hooks.values()),
                attention_hooks=sum(func.__name__ == '_attention_hook'
                                    for layer in layers for func in layer._forward_pre_hooks.values()),
                lora_layers=sum(hasattr(layer, 'lora_A') for layer in model.modules()),
                adapter_names=sorted(getattr(model, 'peft_config', {})),
                active_adapters=model.active_adapters(),
                lora_path=args.lora_path, do_sample=model.generation_config.do_sample,
                num_beams=args.num_beams, eos=processor.tokenizer.eos_token_id,
                max_new_tokens=args.max_new_tokens, alpha=args.perturb_weight, beta=args.attention_weight,
                cfg=args.cfg, use_text=args.use_text)
        elif name in hook_names and frame.f_code.co_filename == str(official) and event == 'return':
            if name == '_embedding_hook':
                record_embedding(calls, evidence, local['mask'], local['output'], result)
            else:
                calls[name] += 1
        elif name == '__call__' and module.endswith('highlighter_modules.guidance') and event == 'call':
            calls['cfg'] += 1
            evidence['cfg_scale'] = local['self'].guidance_scale
        elif event == 'call' and module.startswith('flash_attn') and name.startswith('flash_attn_'):
            calls[name] += 1
        elif name == 'batch_decode' and event == 'call' and parent and parent.f_code.co_name == 'evaluate':
            info = parent.f_locals
            if parent.f_code.co_filename != str(official):
                return
            generated = info['generated_ids']
            inputs = info['inputs']
            prefix = inputs['input_ids'].shape[1]
            tokens = generated.sequences[:, prefix:].tolist()
            mask = info['hl_mask_']
            ids = inputs['input_ids']
            traced.append(dict(question=info['example']['question'], ids=tokens[0], branch_equal=tokens[0] == tokens[1],
                               calls=dict(calls), **evidence, roi_tokens=int(mask.sum()),
                               roi_text_tokens=int((mask & (ids >= 0)).sum()), roi_sha256=tensor_hash(mask),
                               ids_sha256=tensor_hash(ids), pixels_sha256=tensor_hash(inputs['pixel_values']),
                               sizes_sha256=tensor_hash(inputs['image_sizes'])))
            calls.clear()
            evidence.clear()

    sys.argv = [str(official), *argv]
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        runpy.run_path(str(official), run_name='__main__')
    finally:
        sys.setprofile(previous)
        write(receipt, {'runtime': runtime, 'cases': traced})
    require(runtime['processor_sha256'] == source['files'][PROCESSOR] and runtime['crops'] == 16
            and runtime['attention_classes'] == {'Phi3FlashAttention2': 32}
            and runtime['vision_attention_classes'] == {'CLIPAttentionFA2': 24}
            and runtime['backend'] == 'flash_attention_2' and runtime['dtype'] == 'torch.bfloat16'
            and runtime['embedding_hooks'] == 1 and runtime['attention_hooks'] == 0
            and runtime['lora_layers'] > 0 and bool(runtime['active_adapters'])
            and runtime['eos'] == 32000 and runtime['max_new_tokens'] == 256 and runtime['num_beams'] == 1
            and not runtime['do_sample'] and not runtime['use_text']
            and (runtime['alpha'], runtime['beta'], runtime['cfg']) == (0.01, 3.0, 1.5),
            'Smoke runtime contract failed')
    failures = generation_failures(traced)
    require(not failures, 'Smoke generation/hook/CFG/kernel contract failed: ' + '; '.join(failures))
    print('OFFICIAL_ARCD_SMOKE_PASS', len(traced), flush=True)


if __name__ == '__main__':
    observe(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
