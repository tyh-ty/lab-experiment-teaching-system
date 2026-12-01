"""Screen context-fusion gates directly from saved training-source OOF probabilities.

Works with DINO or other arms sharing the frozen action vocabulary. No fitting,
feature encoding, model inference or heldout access is performed by this utility.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_hand_context_model import match_temperature
from hand_reliability_gate import POLICIES, experiment_ids, fuse_in_context, mask_for, metrics
import train_universal_semantic_model as semantic

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oof', type=Path, required=True)
    parser.add_argument('--global-key', default='dino')
    parser.add_argument('--local-key', default='dinohand')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen_path = ROOT / 'output/dataset-audit-20261102-claude/split.csv'
    with frozen_path.open(encoding='utf-8-sig', newline='') as stream:
        frozen = {r['video_id']: r for r in csv.DictReader(stream)}
    with np.load(args.oof, allow_pickle=False) as stored:
        y = stored['truth']; videos = stored['video']; folds = stored['fold']; times = stored['time']
        actions = stored['actions'].tolist()
        global_p = stored[args.global_key]; local_p = stored[args.local_key]
    if actions != semantic.ACTIONS:
        raise ValueError('OOF action order must match protocol vocabulary')
    if not (y.shape == videos.shape == folds.shape == times.shape) or global_p.shape != (len(y), len(actions)) or local_p.shape != global_p.shape:
        raise ValueError('OOF row shapes differ')
    if y.dtype.kind not in 'iu' or ((y < 0) | (y >= len(actions))).any():
        raise ValueError('OOF labels must be valid integer action indices')
    if global_p.dtype.kind != 'f' or local_p.dtype.kind != 'f':
        raise ValueError('OOF probabilities must use floating point dtypes')
    if set(np.unique(folds).tolist()) != {0, 1, 2}:
        raise ValueError('Expected all three source OOF folds')
    if any(str(v) not in frozen or frozen[str(v)]['split'] != 'train' for v in np.unique(videos)):
        raise ValueError('OOF contains unknown or heldout video IDs')
    source_folds = {}
    for video in np.unique(videos):
        picked = videos == video
        digest = hashlib.sha256(y[picked].astype(np.int64).tobytes() + times[picked].astype(np.float64).tobytes()).hexdigest()
        if digest != frozen[str(video)]['labels_sha256']:
            raise ValueError(f'OOF label/time order differs from frozen data: {video}')
        assigned = np.unique(folds[videos == video])
        if len(assigned) != 1:
            raise ValueError(f'Video spans folds: {video}')
        source = frozen[str(video)]['source']
        if source in {'BV164d9BfEor', 'BV1s64y1i747'}:
            source = 'electrical-suspected-series'
        if source in source_folds and source_folds[source] != int(assigned[0]):
            raise ValueError(f'Source spans folds: {source}')
        source_folds[source] = int(assigned[0])
    pendulum = [{'id': name} for name, r in frozen.items() if 'simple-pendulum' in r['frames_dir']]
    mapping = experiment_ids(pendulum)
    known = np.asarray([str(v) in mapping for v in videos])
    if not known.any():
        raise ValueError('No known experiment contexts')
    yy = y[known]; ff = folds[known]
    if set(np.unique(ff).tolist()) != {0, 1, 2}:
        raise ValueError('Known-context rows must cover each of the three folds')
    ids = videos[known]; gp = global_p[known]; lp = local_p[known]
    # Missing-hand support is not in this artifact. Omit that policy rather than
    # fabricating support; all remaining policies depend on probabilities only.
    policies = [p for p in POLICIES if p['mode'] != 'missing-rgb']
    all_results = []; outputs = []; reference = np.zeros_like(gp)
    for policy in policies:
        output = np.zeros_like(gp)
        for video in np.unique(ids):
            picked = ids == video
            allowed = mask_for(mapping[str(video)])
            support_placeholder = np.ones(int(picked.sum()), np.float32)
            output[picked] = fuse_in_context(gp[picked], lp[picked], support_placeholder, allowed, policy)
            values = np.where(allowed[None, :], gp[picked], 0)
            mass = values.sum(1, keepdims=True)
            if (mass <= 0).any():
                raise ValueError('Global OOF has no allowed mass')
            reference[picked] = values / mass
        outputs.append(output)
        all_results.append({'policy': policy, 'pooled': metrics(yy, output),
                            'folds': [metrics(yy[ff == i], output[ff == i]) for i in range(3)]})
    old = all_results[0]
    eligible = [i for i, row in enumerate(all_results)
                if row['pooled']['macro_recall'] >= old['pooled']['macro_recall'] - .005
                and all(a['accuracy'] >= b['accuracy'] - .01 for a, b in zip(row['folds'], old['folds']))]
    selected = max(eligible, key=lambda i: all_results[i]['pooled']['accuracy'])
    report = {'global_key': args.global_key, 'local_key': args.local_key,
              'selected': all_results[selected], 'all_cv': all_results,
              'temperature': match_temperature(outputs[selected], reference),
              'source_fold_groups': source_folds, 'source_rows': len(y), 'context_rows': len(yy),
              'omitted_unknown_context_rows': int((~known).sum()), 'heldout_rows': 0,
              'source_oof_sha256': hashlib.sha256(args.oof.read_bytes()).hexdigest(),
              'limitations': ['Development selection on source OOF, not nested meta-validation.',
                             'Only metadata-known contexts scored; unsupported true labels remain errors.',
                             'Temperature matches acceptance, not probability calibration.',
                             'This utility does not evaluate or change any final/production model.']}
    (args.output / 'selection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'selected': report['selected'], 'temperature': report['temperature']}, indent=2))


if __name__ == '__main__':
    main()
