"""Rank/prune speech-model addition groups using weights, without calibration.

Examples (run from the repository root after installing the speech extra)::

    python examples/speech_models/run_weight_magnitude.py --list
    python examples/speech_models/run_weight_magnitude.py --models openai/whisper-small --steps 1
    python examples/speech_models/run_weight_magnitude.py --task all

``adapters.py`` holds the models. Every run prints its scope and synthetic input shapes.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch_pruning as tp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_pruning as dp
from common.report import parameter_count, write_json
from common.runtime import release_memory
from common.scores import finite
from speech_models.adapters import ADAPTERS, DTYPES, MODELS, FixedContextForward, Options
from speech_models.runner import build_pruner


def magnitude():
    """Build a channel scorer that sums squared weights without normalization."""
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction='sum', normalizer=None)


def checked_forward(model, inputs, seed):
    """Replay a seeded forward pass and require one finite output tensor."""
    # SpeechT5 samples dropout even in eval mode. Compare both models with the same mask.
    devices = [inputs.device.index or 0] if inputs.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(seed)
        output = model(inputs)
    if not isinstance(output, torch.Tensor) or not torch.isfinite(output).all():
        raise RuntimeError('Forward must return one finite tensor')
    return output.detach()


def analyze(prepared, args):
    """Shared ranking/pruning path; no calibration, labels, or gradient backward."""
    model = FixedContextForward(prepared.model, prepared.inputs[1:])
    model = model.to(device=args.device, dtype=DTYPES[args.dtype]).eval()
    model.requires_grad_(True)  # TP builds dependency graphs using autograd.
    primary = prepared.inputs[0]
    inputs = primary.to(device=args.device, dtype=DTYPES[args.dtype] if primary.is_floating_point() else primary.dtype)
    before = parameter_count(model)
    reference = checked_forward(model, inputs, args.seed)
    print('  Inputs:', ', '.join(f'{tuple(t.shape)} {t.dtype}' for t in prepared.inputs), flush=True)
    pruner = build_pruner(model, inputs, prepared.excluded, width_scorer=magnitude(),
                          depth_scorer=dp.AggregateDepthImportance(scorer=magnitude()))
    traced = checked_forward(pruner.model, inputs, args.seed)
    tolerance = 1e-4 if args.dtype == 'float32' else 2e-2
    torch.testing.assert_close(traced, reference, rtol=tolerance, atol=tolerance)
    trace_count = parameter_count(pruner.model)
    result = {'parameters_before_trace': before, 'parameters_before_prune': trace_count,
              'parameters_after_prune': trace_count, 'pruned': [], 'rankings': []}
    for step in range(args.steps + 1):
        ranked = pruner.get_pruning_groups()
        scored = finite(ranked)
        unsupported = [item for item in ranked if not math.isfinite(item.importance)]
        print(f'  Round {step}: {len(ranked)} groups, {len(scored)} scored, {len(unsupported)} unsupported', flush=True)
        for item in scored[:args.top]:
            print(f'    {item.importance:.6g}  {item.group.label}', flush=True)
        for item in unsupported[:args.top]:
            print(f'    unsupported  {item.group.label}: {getattr(item.group, "unsupported_reason", "unscored")}', flush=True)
        if step == 0:
            result['rankings'] = [{'root': item.group.label, 'score': item.importance} for item in scored]
            result['unsupported_groups'] = len(unsupported)
            if not scored:
                raise RuntimeError('No groups have finite magnitude scores')
        if step == args.steps:
            break
        if not scored:
            raise RuntimeError(f'No scored groups remain after {step} of {args.steps} requested steps')
        previous = parameter_count(pruner.model)
        selected = scored[0]
        root_name = selected.group.label
        pruner.step(n=1, groups=[selected])
        output = checked_forward(pruner.model, inputs, args.seed)
        if output.shape != reference.shape:
            raise RuntimeError('Pruning changed the public output shape')
        after = parameter_count(pruner.model)
        if after >= previous:
            raise RuntimeError('Pruning did not reduce the parameter count')
        result['pruned'].append({'root': root_name, 'score': selected.importance,
                                 'removed_parameters': previous - after})
        result['parameters_after_prune'] = after
    if any(p.grad is not None for p in pruner.model.parameters()):
        raise RuntimeError('Unexpected parameter gradients in a magnitude-only run')
    print(f'  Parameters: loaded scope {before:,}; traced {trace_count:,}; '
          f'after pruning {result["parameters_after_prune"]:,}', flush=True)
    return result


def run_one(spec, args):
    """Run one checkpoint and record any failure before releasing its resources."""
    print(f'\n[{spec.task}] {spec.hub_id}\n  Scope: {spec.scope}', flush=True)
    result = {'model': spec.hub_id, 'task': spec.task, 'scope': spec.scope, 'status': 'failed'}
    loaded = prepared = None
    try:
        adapter = ADAPTERS[spec.family]
        loaded = adapter.load(spec, args)
        prepared = adapter.prepare(loaded, args)
        del loaded  # Decoder examples do not retain unused towers/codecs.
        result.update(analyze(prepared, args))
        result['status'] = 'ok'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        print(f'  FAILED: {result["error"]}', flush=True)
    finally:
        loaded = prepared = None
        release_memory(args.device)
    return result


def select_models(args):
    """Validate checkpoint names and restrict the run to the requested tasks."""
    wanted = set(args.models or ())
    known = {s.hub_id for s in MODELS}
    if wanted - known:
        raise ValueError('Unknown models: ' + ', '.join(sorted(wanted - known)) + '; use --list')
    selected = [s for s in MODELS if (args.task == 'all' or s.task == args.task)
                and (not wanted or s.hub_id in wanted)]
    if wanted - {s.hub_id for s in selected}:
        raise ValueError('--models includes entries outside --task; use --task all or the matching task')
    if not selected:
        raise ValueError('No models selected')
    return selected


def parser():
    """Define options for checkpoint selection, tracing and magnitude pruning."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=('asr', 'tts', 'dialogue', 'all'), default='all')
    p.add_argument('--models', nargs='+', help='Registered Hub IDs (space separated; see --list)')
    p.add_argument('--list', action='store_true', help='List registered scopes without loading weights')
    p.add_argument('--steps', type=int, default=0, help='Lowest-magnitude groups to prune per model; 0 only ranks')
    p.add_argument('--top', type=int, default=10)
    p.add_argument('--device', default='cpu')
    p.add_argument('--dtype', choices=DTYPES, default=Options.dtype)
    p.add_argument('--text-length', type=int, default=Options.text_length)
    p.add_argument('--decoder-frames', type=int, default=Options.decoder_frames)
    p.add_argument('--audio-samples', type=int, default=Options.audio_samples, help='Wav2Vec2 waveform length at 16 kHz')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--cache-dir', type=str)
    p.add_argument('--output', type=Path, help='Optional JSON results, including per-model failures')
    return p


def main(argv=None):
    """Run the selected checkpoints and return a nonzero exit code if any fail."""
    p = parser()
    args = p.parse_args(argv)
    if args.steps < 0 or args.top < 1 or min(args.text_length, args.decoder_frames, args.audio_samples) < 2:
        p.error('steps must be nonnegative; top positive; input lengths at least 2')
    try:
        selected = select_models(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.list:
        for spec in selected:
            print(f'{spec.task:8} {spec.hub_id}\n         {spec.scope}')
        return 0
    try:
        torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        p.error(str(exc))
    results = [run_one(spec, args) for spec in selected]
    for task in dict.fromkeys(s.task for s in selected):
        rows = [r for r in results if r['task'] == task]
        print(f'{task}: {sum(r["status"] == "ok" for r in rows)}/{len(rows)} models succeeded')
    if args.output:
        write_json({'score': 'weight-magnitude L2 (sum |w|^2)', 'steps': args.steps, 'results': results},
                   args.output)
    # Per-model failure isolation must not turn an unsuccessful run into success.
    return int(any(r['status'] != 'ok' for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
