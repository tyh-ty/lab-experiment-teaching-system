"""Prepare an offline blend handoff; this module is not imported by the backend.

Optional replay consumes aligned branch probabilities, not images or training data.
Exact candidate semantics: sharpen(w*v3 + (1-w)*(dino+dinohand)/2, T),
then use the existing production recognition function without changing thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def blend_probabilities(v3, dino, dinohand, *, weight_v3, temperature):
    """Combine uncalibrated experts before one temperature transform."""
    if not np.isfinite(weight_v3) or not 0 <= weight_v3 <= 1:
        raise ValueError('weight_v3 must be finite and in [0,1]')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    arrays = [np.asarray(p) for p in (v3, dino, dinohand)]
    if arrays[0].ndim != 2 or arrays[0].shape[1] == 0 or any(p.shape != arrays[0].shape for p in arrays):
        raise ValueError('Branch probability shapes differ')
    for p in arrays:
        if p.dtype.kind != 'f' or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise ValueError('Expected finite, normalized floating branch probabilities')
    p = weight_v3 * arrays[0] + (1-weight_v3) * (arrays[1]+arrays[2])/2
    p = np.maximum(p, 1e-12) ** (1/temperature)
    mass = p.sum(1, keepdims=True)
    if not np.isfinite(p).all() or not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError('Temperature produced invalid or underflowed probability mass')
    return p / mass


def replay(path, weight_v3, temperature, allowed):
    """Offline inference skeleton from exactly aligned, uncalibrated probabilities."""
    from predict_universal_video import recognize
    import train_universal_semantic_model as semantic

    with np.load(path, allow_pickle=False) as stored:
        actions = stored['actions'].tolist()
        if actions != semantic.ACTIONS:
            raise ValueError('Action vocabulary/order differs')
        times = stored['times']
        p = blend_probabilities(stored['v3'], stored['dino'], stored['dinohand'],
                               weight_v3=weight_v3, temperature=temperature)
        if times.shape != (len(p),) or not np.isfinite(times).all() or (times < 0).any() or (np.diff(times) <= 0).any():
            raise ValueError('Invalid probability timestamps')
        # Individual branch timestamps must be present, not inferred from equal length.
        for key in ['v3_times', 'dino_times', 'dinohand_times']:
            if not np.array_equal(stored[key], times):
                raise ValueError('Branch timestamp alignment differs')
        video_hash = str(stored['video_sha256'].item())
        if len(video_hash) != 64 or any(c not in '0123456789abcdef' for c in video_hash):
            raise ValueError('Expected producer video SHA256 identity')
        for key in ['v3_video_sha256', 'dino_video_sha256', 'dinohand_video_sha256']:
            if str(stored[key].item()) != video_hash:
                raise ValueError('Branch video identities differ')
    if not allowed or any(a not in actions for a in allowed):
        raise ValueError('Unknown or empty allowed action set')
    return {'observations': recognize(p, times, actions, allowed),
            'modelInfo': {'name': 'offline-v3-dino-blend', 'windows': len(times),
                          'weight_v3': weight_v3, 'temperature': temperature,
                          'source_probabilities_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'offline_only': True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=ROOT/'output/dino-v3-blend-20261102-antigravity/report.json')
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--weight-v3', type=float, default=.42)
    parser.add_argument('--temperature', type=float, default=.9)
    parser.add_argument('--allowed', default='')
    args = parser.parse_args()
    unit = np.ones((1, 1), dtype=np.float64)
    blend_probabilities(unit, unit, unit, weight_v3=args.weight_v3, temperature=args.temperature)
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads(args.report.read_text(encoding='utf-8'))
    package = ROOT/'output/dinov2-20261102/candidate'
    config = json.loads((package/'config.json').read_text(encoding='utf-8'))
    weights = sorted(package.glob('*member-*.safetensors'))
    normalizers = sorted(package.glob('*member-*-normalization.npz'))
    if len(weights) != 10 or len(normalizers) != 10 or config['arms'] != ['dino', 'dinohand']:
        raise ValueError('DINO candidate package incomplete')
    v3_package = ROOT/'output/universal-semantic-20261031-v3'
    v3_config = json.loads((v3_package/'config.json').read_text(encoding='utf-8'))
    v3_weights = sorted(v3_package.glob('member-*.safetensors'))
    v3_normalizers = sorted(v3_package.glob('member-*-normalization.npz'))
    if len(v3_weights) != 5 or len(v3_normalizers) != 5 or v3_config['actions'] != config['actions']:
        raise ValueError('v3 package incomplete or vocabulary differs')
    manifest = {'state': 'offline_only_pending_audit', 'production_default': 'v3',
                'proposed_switch': 'LAB_ACTION_MODEL=v3|v3-dino',
                'weight_v3': args.weight_v3, 'temperature': args.temperature,
                'weight_selection_provenance': 'NOT established by original evaluation script; await owner OOF evidence',
                'identity_scope': '15 saved heads, normalizers and configs only; feature backbones/hand detector not yet fingerprinted. Replay identities are producer attestations.',
                'artifacts': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [package/'config.json', *weights, *normalizers,
                                        v3_package/'config.json', *v3_weights, *v3_normalizers]},
                'source_report': str(args.report.resolve()),
                'source_report_sha256': hashlib.sha256(args.report.read_bytes()).hexdigest(),
                'note': 'No backend changes, no feature encoding, no training, no launch switch applied.'}
    for filename, obj in [('manifest.json', manifest), ('source-metrics.json', report)]:
        (args.output/filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.replay is not None:
        result = replay(args.replay, args.weight_v3, args.temperature, args.allowed.split(','))
        (args.output/'observations.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'status': manifest['state']}, indent=2))


if __name__ == '__main__':
    main()
