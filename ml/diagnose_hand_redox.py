"""Read-only frozen-head diagnostic for the redox regression; CPU inference only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from calibrate_hand_context_model import load_arm, sharpen
from train_hand_context_model import Inputs, probabilities
import train_universal_semantic_model as semantic
from train_temporal_segmentation import allowed_for, window_head_probabilities
from predict_universal_video import load_members, restrict

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'output/hand-crop-20261102'
VIDEO = 'BV1xa1hYHE6C'


def render_errors(folder: Path) -> None:
    """Inspect representative cached-image crops; never rerun model inference."""
    import cv2
    from PIL import Image, ImageDraw
    from extract_hand_features import crop_square, fill_boxes

    stored = np.load(folder / 'probabilities.npz', allow_pickle=False)
    with (folder / 'windows.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    y = stored['truth']
    correct = stored['rgb_control_restricted'].argmax(1) == y
    failed = stored['calibrated_restricted'].argmax(1) != y
    background = y == semantic.ACTIONS.index('background')
    candidates = np.flatnonzero(correct & failed & background)
    selected = []
    for index in candidates:
        if not selected or float(rows[index]['time']) - float(rows[selected[-1]]['time']) >= 20:
            selected.append(int(index))
    selected = [selected[i] for i in np.linspace(0, len(selected)-1, min(6,len(selected)), dtype=int)]
    with (PACKAGE / 'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
        frames = next(row for row in csv.DictReader(stream) if row['video_id'] == VIDEO)
    paths = sorted(Path(frames['frames_dir']).glob('frame_*.jpg'))
    boxes = fill_boxes(np.load(PACKAGE / 'boxes' / f'{VIDEO}.npy', allow_pickle=False))
    sheet = Image.new('RGB', (1040, max(1,(len(selected)+1)//2)*225), 'white')
    draw = ImageDraw.Draw(sheet)
    metadata = []
    for cell, index in enumerate(selected):
        timestamp = float(rows[index]['time'])
        frame = min(int(timestamp*5),len(paths)-1)
        image = cv2.imread(str(paths[frame]))
        full = Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));full.thumbnail((310,180))
        crop = None
        if np.isfinite(boxes[frame,0]):
            pixels = np.clip((crop_square(image,boxes[frame]).transpose(1,2,0)+1)*127.5,0,255).astype(np.uint8)
            crop = Image.fromarray(pixels).resize((180,180))
        x,ypos=(cell%2)*520,(cell//2)*225
        sheet.paste(full,(x,ypos+36))
        if crop is not None:
            sheet.paste(crop,(x+320,ypos+36))
        draw.text((x+4,ypos+2),f't={timestamp:.1f}s truth=background; RGB correct, blend wrong',fill='black')
        draw.text((x+4,ypos+18),f"blend={rows[index]['calibrated_restricted']} support={rows[index]['hand_context_support']}",fill='black')
        metadata.append({'time':timestamp,'frame_index':frame,'source_image':str(paths[frame]),
                         'truth':'background','rgb':rows[index]['rgb_control_restricted'],
                         'blend':rows[index]['calibrated_restricted'],'context_support':rows[index]['hand_context_support']})
    sheet.save(folder / 'background-error-crops.jpg')
    (folder / 'background-error-crops.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


def cached_rgb(spec, cache, backbone, device):
    return np.load(cache / f'{spec.dataset_id}.npy', allow_pickle=False)


def confusion(y: np.ndarray, p: np.ndarray) -> dict:
    predicted = p.argmax(1)
    matrix = np.zeros((26, 26), dtype=np.int64)
    np.add.at(matrix, (y, predicted), 1)
    per_class = {}
    for label in np.unique(y):
        row = matrix[label]
        per_class[semantic.ACTIONS[label]] = {
            'windows': int(row.sum()), 'correct': int(row[label]),
            'recall': float(row[label] / row.sum()),
            'predicted_as': {semantic.ACTIONS[i]: int(n) for i, n in enumerate(row) if n}}
    return {**semantic.score(y, p), 'per_class': per_class, 'confusion_matrix': matrix.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    if args.render_only:
        render_errors(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = torch.device('cpu')
    semantic.rgb_features = cached_rgb
    annotations = json.loads((ROOT / 'ml/annotations/public-videos-20261031.json').read_text(encoding='utf-8'))
    relative, segments = next((key, value) for key, value in annotations['videos'].items() if key.endswith('/' + VIDEO))
    video = semantic.segment_video(VIDEO, VIDEO, ROOT / annotations['root'] / relative / 'frames_5fps', segments, None, device, 1)
    with (ROOT / 'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig', newline='') as stream:
        frozen = next(row for row in csv.DictReader(stream) if row['video_id'] == VIDEO)
    assert hashlib.sha256(video['labels'].tobytes() + video['times'].tobytes()).hexdigest() == frozen['labels_sha256']
    inputs = Inputs(PACKAGE / 'features', [video])
    rgb = load_arm(PACKAGE / 'model', 'rgb', device)
    hand = load_arm(PACKAGE / 'model', 'hand', device)
    v3, actions = load_members(ROOT / 'output/universal-semantic-20261031-v3', device)
    assert actions == semantic.ACTIONS and len(rgb) == len(hand) == len(v3) == 5
    calibrated = json.loads((PACKAGE / 'calibrated/report.json').read_text(encoding='utf-8'))
    temperature = calibrated['temperature']['temperature']
    p_rgb = probabilities(rgb, inputs(video, 'rgb'), device)
    p_hand = probabilities(hand, inputs(video, 'hand'), device)
    p_blend = (p_rgb + p_hand) / 2
    values = {'v3': window_head_probabilities(v3, video, device), 'rgb_control': p_rgb,
              'hand_only': p_hand, 'blend': p_blend, 'calibrated': sharpen(p_blend, temperature)}
    allowed = allowed_for('redox')
    scores = {}; transformed = {}; arrays = {'truth': video['labels'], 'times': video['times']}
    for name, p in values.items():
        assert np.isfinite(p).all()
        transformed[name] = restrict(p, actions, allowed)
        scores[name] = {'unrestricted': confusion(video['labels'], p),
                        'restricted': confusion(video['labels'], transformed[name])}
        arrays[name] = p
        arrays[name + '_restricted'] = transformed[name]
    assert np.array_equal(values['blend'].argmax(1), values['calibrated'].argmax(1))
    original = json.loads((PACKAGE / 'model/report.json').read_text(encoding='utf-8'))
    expected = {'v3': original['baseline_v3'], 'rgb_control': original['control_rgb'], 'calibrated': calibrated['candidate']}
    reproduction = {}
    for name, source in expected.items():
        old = source['per_video'][VIDEO]['correct']
        new = scores[name]['unrestricted']['correct']
        reproduction[name] = {'saved_correct': old, 'diagnostic_correct': new, 'difference': new - old}
        if abs(new - old) > 2:
            raise ValueError(f'Unexpected frozen prediction drift for {name}: {new} vs {old}')
    with np.load(PACKAGE / 'features' / f'{VIDEO}.npz', allow_pickle=False) as stored:
        present = stored['present']
    ends = np.minimum((video['times'] * 5).astype(int), len(present) - 1)
    chosen = np.maximum(0, ends[:, None] - 3 * np.arange(5, -1, -1))
    support = present[chosen].mean(1)
    rows = []
    for i, (t, y) in enumerate(zip(video['times'], video['labels'])):
        row = {'time': float(t), 'truth': actions[y], 'hand_context_support': float(support[i])}
        for name, p in values.items():
            row[name] = actions[int(p[i].argmax())]
            row[name + '_restricted'] = actions[int(transformed[name][i].argmax())]
        rows.append(row)
    with (args.output / 'windows.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(args.output / 'probabilities.npz', **arrays)
    report = {'video': VIDEO, 'allowed': allowed, 'scores': scores, 'reproduction': reproduction,
              'temperature': temperature, 'label_time_hash_matches': True, 'training_runs': 0,
              'limitations': ['Known weak-labelled public video; this diagnoses regression, not a new test.',
                             'Frozen heads inferred on CPU; no fitting, temperature search or artifact changes.',
                             'Restricted window confusion is before page smoothing/segment thresholds.']}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'reproduction': reproduction, 'accuracy': {n: {k: v['accuracy'] for k, v in s.items()} for n, s in scores.items()}}, indent=2))


if __name__ == '__main__':
    main()
