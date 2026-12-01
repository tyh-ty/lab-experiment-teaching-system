"""Isolated last-attention LoRA experiment, with protected-blend teacher."""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_emotion_weak as weak

DEST = weak.ROOT / 'output/emotion-adapter-20261102-codex'
CONFIG = {'seed': 20261103, 'per_source_class_cap': 200, 'epochs': 2, 'batch_size': 8,
          'rank': 4, 'alpha': 4, 'lr': .00005, 'weight_decay': .01,
          'adapter_locations': ['blocks[-1].attn.qkv', 'blocks[-1].attn.proj'],
          'teacher': 'protected_blend frozen FP32 backbone +128-hidden residual head',
          'loss': 'domain/class-balanced CE(label smoothing .05) +2*KL(student/T,teacher/T)*T^2, T=2',
          'selection': '.8 mean validation macroF1 + .2 pooled fear/disgust recall across all3validation domains; strict gain and original protection, else epoch0',
          'protection': 'relative protected_blend: FER accuracy drop<=.005, others<=.01; each MF1drop<=.01; each neutral recall drop<=.03',
          'precision': 'BF16 training; FP32 validation/test; original grayscale resize rule',
          'memory_fraction': .25, 'threads': 2, 'deployment': False,
          'historical_tests': 'previously viewed, not blind; opened only after adapter selection lock'}


def helper_receipts(*modules):
    """Bind the actual imported helpers, rather than guessed module locations."""
    return {str(Path(module.__file__).resolve()): weak.sha256(module.__file__) for module in modules}


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=4):
        super().__init__()
        self.base = base
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=5 ** .5)
        self.factor = alpha / rank

    def forward(self, x):
        return self.base(x) + nn.functional.linear(nn.functional.linear(x, self.a), self.b) * self.factor


class Student(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        for p in backbone.parameters():
            p.requires_grad_(False)
        attention = backbone.blocks[-1].attn
        attention.qkv = LoRALinear(attention.qkv, CONFIG['rank'], CONFIG['alpha'])
        attention.proj = LoRALinear(attention.proj, CONFIG['rank'], CONFIG['alpha'])
        for key, value in head.items():
            self.register_buffer(key, torch.as_tensor(value))

    def forward(self, x):
        features = self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)
        logits = self.backbone.head(features)
        hidden = torch.relu(nn.functional.linear((features - self.mean) / self.scale, self.w1, self.b1))
        return logits + nn.functional.linear(hidden, self.w2, self.b2)


def subset(rows, cap):
    groups = defaultdict(list)
    for row in rows:
        if row['original_split'].lower() not in ('train', 'training'):
            raise ValueError('Only official training rows may be selected')
        groups[row['source'], row['truth']].append(row)
    selected = []
    for group in sorted(groups):
        ordered = sorted(groups[group], key=lambda r: hashlib.sha256((str(CONFIG['seed']) + r['id']).encode()).hexdigest())
        selected.extend(ordered[:cap])
    if len({r['id'] for r in selected}) != len(selected) or len({r['hash'] for r in selected}) != len(selected):
        raise ValueError('Subset must have unique IDs and canonical hashes')
    return selected


def score(values):
    if set(values) != set(weak.VAL):
        raise ValueError('Only validation domains select the model')
    numerator = sum(values[r]['per_class'][c]['recall'] * values[r]['per_class'][c]['support'] for r in weak.VAL for c in ('fear', 'disgust'))
    denominator = sum(values[r]['per_class'][c]['support'] for r in weak.VAL for c in ('fear', 'disgust'))
    return float(.8 * np.mean([values[r]['macro_f1'] for r in weak.VAL]) + .2 * numerator / denominator)


def loss_terms(student, teacher, truth, weights):
    ce = nn.functional.cross_entropy(student.float(), truth, reduction='none', label_smoothing=.05)
    kd = nn.functional.kl_div(nn.functional.log_softmax(student.float() / 2, dim=1), nn.functional.softmax(teacher.float() / 2, dim=1), reduction='batchmean') * 4
    return (ce * weights).mean() + 2 * kd


def adapter_state(student):
    return {name: p.detach().cpu().clone() for name, p in student.named_parameters() if p.requires_grad}


def apply_state(student, state):
    parameters = dict(student.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))


def event(stage, **values):
    line = json.dumps({'stage': stage, 'time': time.strftime('%Y-%m-%dT%H:%M:%S'), **values})
    print(line, flush=True)
    with (DEST / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def run():
    sys.path[:0] = [str(weak.OLD), str(weak.OLD.parent / 'partial')]
    import scale_train as shared
    import partial_train as partial
    import cv2
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(CONFIG['memory_fraction'])
    if weak.sha256(shared.CHECKPOINT) != shared.CHECKPOINT_SHA:
        raise ValueError('Trusted source checkpoint changed')
    full_rows = weak.read_json(weak.OLD / 'external-arm-manifest.json')['rows']
    rows = subset(full_rows, CONFIG['per_source_class_cap'])
    manifest = shared.data.old_manifest()
    validation_rows = {}
    fer_path = next(r['storage']['path'] for r in rows if r['source'] == 'fer')
    for role in weak.VAL:
        rr = shared.eval_rows(role, manifest)
        for row in rr:
            if row['source'] == 'fer':
                row['storage'] = {'kind': 'fer_csv', 'path': fer_path, 'member': 'fer2013.csv', 'row': int(row['id'].split('/')[1])}
        validation_rows[role] = rr
    all_eval = [r for role in weak.VAL + weak.TEST for r in manifest['roles'][role]]
    if {r['hash'] for r in rows} & {r['hash'] for r in all_eval}:
        raise ValueError('Training overlaps protected evaluation')
    head_path = weak.DEST / 'blend/selected-head.npz'
    selection = weak.read_json(weak.DEST / 'blend/selection.json')
    if weak.sha256(head_path) != selection['sha256']:
        raise ValueError('Protected-blend head changed')
    with np.load(head_path, allow_pickle=False) as archive:
        head = {k: archive[k] for k in archive.files}
    features = weak.load_cache(weak.OLD / 'features/external-arm-100000.npz', weak.row_digest(full_rows))
    teacher_all = weak.predict(features, head)
    by_id = {r['id']: i for i, r in enumerate(full_rows)}
    teacher = teacher_all[[by_id[r['id']] for r in rows]]
    validation_cache = {r: weak.load_cache(weak.OLD / 'features' / (r + '.npz'), weak.row_digest(manifest['roles'][r])) for r in weak.VAL}
    baseline = {r: weak.metrics(a['truth'], weak.predict(a, head)) for r, a in validation_cache.items()}
    if (DEST / 'protocol.json').exists():
        raise FileExistsError('Adapter experiment already declared; no silent restart')
    DEST.mkdir(exist_ok=True)
    plan_path = DEST / 'predeclared-plan.json'
    if plan_path.exists() and weak.read_json(plan_path)['config'] != CONFIG:
        raise ValueError('Predeclared recipe changed')
    script_sha = weak.sha256(__file__)
    tests_sha = weak.sha256(weak.ROOT / 'ml/test_train_emotion_adapter.py')
    inputs = [shared.CHECKPOINT, head_path, weak.DEST / 'blend/selection.json', weak.OLD / 'external-arm-manifest.json',
              weak.ROOT / 'output/emotion-expw-full-20261026/work/data-manifest.json']
    inputs += [weak.OLD / 'features' / (role + suffix) for role in ('external-arm-100000',) + weak.VAL for suffix in ('.npz', '.json')]
    protocol = {'config': CONFIG, 'script_sha256': script_sha, 'tests_sha256': tests_sha,
                   'predeclared_plan_sha256': weak.sha256(plan_path) if plan_path.exists() else None,
                   'inputs': {**{str(path): weak.sha256(path) for path in inputs}, **helper_receipts(weak, shared, shared.data, partial)},
                   'training_manifest_sha256': weak.sha256(weak.OLD / 'external-arm-manifest.json'), 'head_sha256': weak.sha256(head_path),
                   'source_checkpoint_sha256': shared.CHECKPOINT_SHA, 'n': len(rows), 'row_digest': weak.row_digest(rows),
                   'counts': {s: dict(Counter(weak.CLASSES[r['truth']] for r in rows if r['source'] == s)) for s in ('fer', 'raf', 'expw')},
                   'runtime': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}, 'test_arrays_read': False}
    weak.save_once(DEST / 'protocol.json', protocol)
    weak.save_once(DEST / 'training-manifest.json', {'n': len(rows), 'rows': rows})
    store = partial.safe_store(rows + [r for rr in validation_rows.values() for r in rr])
    torch.manual_seed(CONFIG['seed'])
    torch.cuda.manual_seed_all(CONFIG['seed'])
    student = Student(shared.model_load(), head).cuda().eval()
    frozen = {name: p.detach().cpu().clone() for name, p in student.named_parameters() if not p.requires_grad}
    initial = adapter_state(student)
    best_state = initial
    best = {'epoch': 0, 'score': score(baseline), 'validation': baseline}
    # Verify zero-initialization equivalence against real cached validation crops.
    parity = []
    with torch.inference_mode():
        for role, rr in validation_rows.items():
            x = torch.as_tensor(partial.batch_x(rr[:4], store), device='cuda')
            actual = student(x).cpu().numpy()
            expected = weak.predict({k: v[:4] for k, v in validation_cache[role].items()}, head)
            if not np.allclose(actual, expected, atol=3e-4, rtol=3e-4):
                raise ValueError('Zero LoRA initial teacher equivalence failed')
            parity.append({'role': role, 'n': 4, 'max_error': float(np.abs(actual - expected).max())})
    weak.save_once(DEST / 'initial-equivalence.json', parity)
    weights = partial.row_weights(rows) * len(rows)
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    history = []
    event('training_start', n=len(rows), trainable_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad))
    for epoch in range(1, CONFIG['epochs'] + 1):
        order = np.random.default_rng(np.random.SeedSequence([CONFIG['seed'], epoch])).permutation(len(rows))
        losses = []
        for step, (indices, x) in enumerate(partial.batches(rows, order, store, CONFIG['batch_size'])):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = student(x)
            value = loss_terms(z, torch.as_tensor(teacher[indices], device='cuda'), torch.tensor([rows[int(i)]['truth'] for i in indices], device='cuda'), torch.as_tensor(weights[indices], device='cuda'))
            if not bool(torch.isfinite(value)):
                raise ValueError('Nonfinite adapter objective')
            value.backward()
            optimizer.step()
            losses.append(float(value.detach()))
            if step % 100 == 0:
                event('train_progress', epoch=epoch, step=step, completed=min((step + 1) * CONFIG['batch_size'], len(rows)))
        values = {}
        with torch.inference_mode():
            for role, rr in validation_rows.items():
                logits = [student(x).cpu().numpy() for _, x in partial.batches(rr, np.arange(len(rr)), store, CONFIG['batch_size'])]
                values[role] = weak.metrics(np.array([r['truth'] for r in rr]), np.concatenate(logits))
        eligible = weak.protected(values, baseline) and score(values) > best['score'] + 1e-12
        if eligible:
            best = {'epoch': epoch, 'score': score(values), 'validation': values}
            best_state = adapter_state(student)
        record = {'epoch': epoch, 'objective': float(np.mean(losses)), 'validation': values, 'score': score(values), 'accepted': eligible}
        history.append(record)
        torch.save(adapter_state(student), DEST / f'epoch-{epoch:03d}.pt')
        weak.save_once(DEST / f'epoch-{epoch:03d}.json', record)
        event('validation', epoch=epoch, selected_epoch=best['epoch'], score=score(values), accepted=eligible)
    current = dict(student.named_parameters())
    frozen_changed = [name for name, before in frozen.items() if not torch.equal(before, current[name].detach().cpu())]
    trained = adapter_state(student)
    changed = {name: float((trained[name] - initial[name]).abs().max()) for name in trained}
    if frozen_changed or not any(changed.values()):
        raise ValueError('Parameter change verification failed')
    weak.save_once(DEST / 'parameter-evidence.json', {'frozen_changed': frozen_changed, 'frozen_tensor_count': len(frozen), 'adapter_max_abs_delta': changed,
                   'trainable_parameter_count': sum(p.numel() for p in student.parameters() if p.requires_grad), 'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    torch.save(best_state, DEST / 'selected-adapter.pt')
    weak.verify_frozen_inputs(protocol, __file__, weak.ROOT / 'ml/test_train_emotion_adapter.py')
    locked = {**best, 'completed_epochs': CONFIG['epochs'], 'n': len(rows), 'adapter_sha256': weak.sha256(DEST / 'selected-adapter.pt'), 'test_arrays_read': False}
    weak.save_once(DEST / 'selection.json', locked)
    apply_state(student, best_state)
    # Test source pixels/predictions are accessed only after the above selection lock.
    test_store = shared.ImageStore()
    evaluation = {}
    for role in weak.TEST:
        rr = shared.eval_rows(role, manifest)
        cache = weak.load_cache(weak.OLD / 'features' / (role + '.npz'), weak.row_digest(manifest['roles'][role]))
        with torch.inference_mode():
            logits = np.concatenate([student(x).cpu().numpy() for _, x in partial.batches(rr, np.arange(len(rr)), test_store, CONFIG['batch_size'])])
        teacher_z = weak.predict(cache, head)
        evaluation[role] = {'protected_blend': weak.metrics(cache['truth'], teacher_z), 'adapter_selected': weak.metrics(cache['truth'], logits)}
        np.savez_compressed(DEST / (role + '-predictions.npz'), truth=cache['truth'], protected_blend=teacher_z, adapter_selected=logits)
    weak.save_once(DEST / 'results.json', {'selection': locked, 'test': evaluation, 'test_passes': 1, 'scope': 'rank4 last-attention LoRA on deterministic bounded training subset; historical fixed tests, not blind; no deployment', 'production_model_written': False})
    event('complete', selected_epoch=best['epoch'], n=len(rows))


if __name__ == '__main__':
    run()
