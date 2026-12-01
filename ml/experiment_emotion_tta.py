"""Fixed real-image flip TTA and validation-only bounded class-bias experiment."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import train_emotion_weak as weak

DEST = weak.ROOT / 'output/emotion-tta-calibration-20261102-codex'
CONFIG = {'seed': 20261102, 'bias_steps': 200, 'bias_lr': .01, 'bias_l2': .1,
          'bias_bound': .25, 'bias_scales': [0., .25, .5, 1.], 'batch_size': 16,
          'tta': 'mean of original and true horizontal-image-flip logits; same two views for both FP32 models',
          'calibration': 'one global seven-class centered bias, validation only, equal domain mass sqrt inverse class CE; fixed final step, no epoch picking',
          'selection': '.8 equal-domain macroF1 + .2 support-pooled fear/disgust recall; strict gain over zero bias; earliest scale tie',
          'protection': 'both same-mode and own noTTA baseline: FER accuracy drop<=.005; other accuracy<=.01; each domain macroF1<=.01 and neutral recall<=.03',
          'test': 'only after all four model/mode calibration choices locked; historical repeated tests, not blind',
          'gpu_fraction': .2, 'threads': 2, 'deployment': 'none'}


def average_logits(first, second):
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 7 or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('Aligned finite seven-class logits required')
    return (first + second) * .5


def selection_score(values):
    if set(values) != set(weak.VAL):
        raise ValueError('Only validation roles may select')
    numerator = denominator = 0.
    for role in weak.VAL:
        for name in ('fear', 'disgust'):
            item = values[role]['per_class'][name]
            denominator += item['support']
            numerator += item['recall'] * item['support']
    if not denominator:
        raise ValueError('Weak-class support missing')
    return float(.8 * np.mean([values[r]['macro_f1'] for r in weak.VAL]) + .2 * numerator / denominator)


def fit_bias(arrays):
    if set(arrays) != set(weak.VAL):
        raise ValueError('Only validation logits may fit class biases')
    torch.set_num_threads(2)
    zs, ys, weights = [], [], []
    for role in weak.VAL:
        y = arrays[role]['truth'].astype(np.int64)
        z = arrays[role]['logits'].astype(np.float32)
        counts = np.bincount(y, minlength=7)
        if z.shape != (len(y), 7) or counts.min() == 0 or not np.isfinite(z).all():
            raise ValueError('Invalid validation logits/support')
        w = np.sqrt(len(y) / (7 * counts[y]))
        zs.append(z)
        ys.append(y)
        weights.append(w / w.sum() / 3)
    z, y, w = [torch.as_tensor(np.concatenate(a)) for a in (zs, ys, weights)]
    bias = torch.zeros(7, requires_grad=True)
    optimizer = torch.optim.Adam([bias], lr=CONFIG['bias_lr'])
    for _ in range(CONFIG['bias_steps']):
        optimizer.zero_grad(set_to_none=True)
        loss = (torch.nn.functional.cross_entropy(z + bias, y, reduction='none') * w).sum() + CONFIG['bias_l2'] * bias.square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            bias -= bias.mean()
            bias *= min(1., CONFIG['bias_bound'] / max(float(bias.abs().max()), 1e-12))
    return bias.detach().numpy().copy()


def state_load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def evaluate(arrays, logits):
    return {r: weak.metrics(arrays[r]['truth'], logits[r]) for r in weak.VAL}


def validation_rows(manifest, eval_rows_fn, fer_csv_path):
    result = {}
    for role in weak.VAL:
        rows = []
        for original in eval_rows_fn(role, manifest):
            row = dict(original)
            if row['source'] == 'fer':
                row['storage'] = {'kind': 'fer_csv', 'path': str(fer_csv_path), 'member': 'fer2013.csv', 'row': int(row['id'].split('/')[1])}
            rows.append(row)
        result[role] = rows
    return result


def extract_flip(role, rows, model, store, shared):
    start = time.perf_counter()
    features, logits = [], []
    with torch.inference_mode():
        for offset in range(0, len(rows), CONFIG['batch_size']):
            images = [np.ascontiguousarray(store.image(r)[:, ::-1]) for r in rows[offset:offset + CONFIG['batch_size']]]
            x = torch.as_tensor(np.stack([shared.preprocess(image) for image in images]), device='cuda')
            f = model.forward_head(model.forward_features(x), pre_logits=True)
            z = model.head(f)
            features.append(f.cpu().numpy())
            logits.append(z.cpu().numpy())
            if offset % 1600 == 0:
                print(json.dumps({'stage': 'real_flip_extract', 'role': role, 'done': min(offset + len(images), len(rows)), 'total': len(rows)}), flush=True)
    arrays = {'features': np.concatenate(features), 'logits': np.concatenate(logits), 'truth': np.array([r['truth'] for r in rows], np.int64)}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite flip inference')
    directory = DEST / 'flipped-features'
    directory.mkdir(exist_ok=True)
    path = directory / (role + '.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    weak.save_once(path.with_suffix('.json'), {'role': role, 'row_sha256': weak.row_digest(rows), 'checkpoint_sha256': weak.CHECKPOINT_SHA,
                   'view': 'horizontal flip real decoded BGR crop before historical preprocessing', 'npz_sha256': weak.sha256(path), 'seconds': time.perf_counter() - start})
    return arrays


def benchmark(model, states):
    x = torch.zeros((CONFIG['batch_size'], 3, 224, 224), device='cuda')
    output = {}
    with torch.inference_mode():
        for views in (1, 2):
            for _ in range(2):
                model(x)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                for _ in range(views):
                    f = model.forward_head(model.forward_features(x), pre_logits=True)
                    z = model.head(f).cpu().numpy()
                    a = {'features': f.cpu().numpy(), 'logits': z}
                    for state in states.values():
                        weak.predict(a, state)
            torch.cuda.synchronize()
            output[str(views) + '_views_ms_per_image'] = (time.perf_counter() - start) * 1000 / (5 * len(x))
    output['scope'] = 'warm synthetic tensor model compute plus both CPU residual heads; excludes decode/crop, not production video latency'
    return output


def run():
    if (DEST / 'protocol.json').exists():
        raise FileExistsError('Declared experiment cannot silently rerun or overwrite')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_per_process_memory_fraction(CONFIG['gpu_fraction'])
    sys.path.insert(0, str(weak.OLD))
    import scale_train as shared
    shared.cv2.setNumThreads(1)
    if weak.sha256(shared.CHECKPOINT) != weak.CHECKPOINT_SHA:
        raise ValueError('Source checkpoint changed')
    heads = {'previous100k': weak.OLD / 'runs/100000/selected-head.npz', 'protected_blend': weak.DEST / 'blend/selected-head.npz'}
    previous_selection = weak.read_json(weak.OLD / 'runs/100000/selection.json')
    blend_selection = weak.read_json(weak.DEST / 'blend/selection.json')
    expected = {'previous100k': previous_selection['selected_head_sha256'], 'protected_blend': blend_selection['sha256']}
    if any(weak.sha256(path) != expected[name] for name, path in heads.items()):
        raise ValueError('Selected FP32 residual head changed')
    states = {name: state_load(path) for name, path in heads.items()}
    manifest_path = weak.ROOT / 'output/emotion-expw-full-20261026/work/data-manifest.json'
    manifest = weak.read_json(manifest_path)
    fer_csv = weak.ROOT / 'ml/cache/fer2013-cc0.zip'
    code_sha = weak.sha256(__file__)
    tests_path = Path(__file__).with_name('test_experiment_emotion_tta.py')
    tests_sha = weak.sha256(tests_path)
    partial_script = weak.OLD.parent / 'partial/partial_train.py'
    inputs = {str(p): weak.sha256(p) for p in [manifest_path, shared.CHECKPOINT, fer_csv, partial_script, *heads.values(), Path(weak.__file__), weak.OLD / 'scale_train.py', weak.OLD / 'scale_pipeline.py']}
    weak.save_once(DEST / 'protocol.json', {'config': CONFIG, 'script_sha256': code_sha, 'tests_sha256': tests_sha, 'inputs': inputs,
                   'precision': 'FP32 CUDA, no autocast; unchanged shared historical preprocess', 'test_access': False,
                   'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0)},
                   'limits': 'historical tests not blind, pretraining/crossdataset identity overlap unknown, no deployment; online code owned by other agent'})
    model = shared.model_load()
    sys.path.insert(0, str(partial_script.parent))
    import partial_train
    val_rows = validation_rows(manifest, shared.eval_rows, fer_csv)
    # safe_store only decodes requested train/validation FER CSV rows; it
    # explicitly rejects PrivateTest and the combined evaluation NPZ container.
    store = partial_train.safe_store([row for rows in val_rows.values() for row in rows])
    arrays = {r: weak.load_cache(weak.OLD / 'features' / (r + '.npz'), weak.row_digest(manifest['roles'][r])) for r in weak.VAL}
    # Check current original forward vs provenance-checked cache on real validation crops.
    for role in weak.VAL:
        rows = val_rows[role]
        with torch.inference_mode():
            x = torch.as_tensor(np.stack([shared.preprocess(store.image(r)) for r in rows[:4]]), device='cuda')
            z = model(x).cpu().numpy()
        if not np.allclose(z, arrays[role]['logits'][:4], atol=3e-4, rtol=3e-4):
            raise ValueError('Current backbone/cache original-view parity differs')
    flipped = {r: extract_flip(r, val_rows[r], model, store, shared) for r in weak.VAL}
    selections = {}
    validation_report = {}
    for name, state in states.items():
        original_z = {r: weak.predict(a, state) for r, a in arrays.items()}
        tta_z = {r: average_logits(original_z[r], weak.predict(flipped[r], state)) for r in weak.VAL}
        no_tta_values = evaluate(arrays, original_z)
        for mode, values_z in [('no_tta', original_z), ('flip_tta', tta_z)]:
            key = name + '/' + mode
            base = evaluate(arrays, values_z)
            fitted = fit_bias({r: {'truth': arrays[r]['truth'], 'logits': values_z[r]} for r in weak.VAL})
            best = {'scale': 0., 'score': selection_score(base), 'bias': np.zeros(7, np.float32).tolist(), 'validation': base, 'protected_vs_no_tta': weak.protected(base, no_tta_values)}
            grid = []
            for scale in CONFIG['bias_scales']:
                values = evaluate(arrays, {r: z + fitted * scale for r, z in values_z.items()})
                safe = weak.protected(values, base) and weak.protected(values, no_tta_values)
                score = selection_score(values)
                grid.append({'scale': scale, 'score': score, 'protected': safe, 'validation': values})
                if safe and score > best['score'] + 1e-12:
                    best = {'scale': scale, 'score': score, 'bias': (fitted * scale).tolist(), 'validation': values, 'protected_vs_no_tta': True}
            selections[key] = best
            validation_report[key] = {'uncalibrated': base, 'grid': grid, 'fitted_bias': fitted.tolist()}
    for path, digest in inputs.items():
        if weak.sha256(path) != digest:
            raise ValueError('Frozen experiment input changed before tests')
    if weak.sha256(__file__) != code_sha or weak.sha256(tests_path) != tests_sha:
        raise ValueError('Script/tests changed before tests')
    lock = {'selections': selections, 'test_arrays_read': False, 'protocol_sha256': weak.sha256(DEST / 'protocol.json'), 'script_sha256': code_sha, 'tests_sha256': tests_sha}
    weak.save_once(DEST / 'validation.json', validation_report)
    weak.save_once(DEST / 'all-selections-frozen.json', lock)
    timing = benchmark(model, states)
    evaluation = {}
    # Only after the selection lock may this loader materialize historical
    # TEST pixels. It is separate from the validation-only store above.
    test_store = shared.ImageStore()
    for role in weak.TEST:
        a = weak.load_cache(weak.OLD / 'features' / (role + '.npz'), weak.row_digest(manifest['roles'][role]))
        weak.validate_rows(a, manifest['roles'][role])
        flip = extract_flip(role, shared.eval_rows(role, manifest), model, test_store, shared)
        outputs = {}
        for name, state in states.items():
            z = weak.predict(a, state)
            for mode, logits in [('no_tta', z), ('flip_tta', average_logits(z, weak.predict(flip, state)))]:
                key = name + '/' + mode
                outputs[key] = logits
                outputs[key + '/calibrated'] = logits + np.array(selections[key]['bias'], dtype=np.float32)
        evaluation[role] = {name: weak.metrics(a['truth'], z) for name, z in outputs.items()}
        with (DEST / (role + '-predictions.npz')).open('xb') as stream:
            np.savez_compressed(stream, truth=a['truth'], ids=np.array([r['id'] for r in manifest['roles'][role]]), **outputs)
    if weak.sha256(__file__) != code_sha or weak.sha256(tests_path) != lock['tests_sha256']:
        raise ValueError('Frozen code/tests changed during inference')
    weak.save_once(DEST / 'results.json', {'test': evaluation, 'selection': selections, 'timing': timing, 'test_passes': 1,
                   'scope': 'same FP32 head families, matched original/real flip views; calibration validation only; no production change',
                   'limitations': ['historical fixed tests not blind', 'not camera/video acceptance', 'no guarantee of 90%', 'TTA approximately doubles backbone compute']})
    weak.save_once(DEST / 'SHA256SUMS.json', {str(p.relative_to(DEST)): weak.sha256(p) for p in DEST.rglob('*') if p.is_file()})
    print(json.dumps({'stage': 'complete', 'results': str(DEST / 'results.json')}), flush=True)


if __name__ == '__main__':
    run()
