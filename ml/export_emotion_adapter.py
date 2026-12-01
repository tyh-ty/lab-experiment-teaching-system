"""Merge the locked LoRA state into two weights and export a research ONNX."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

import train_emotion_adapter as adapter


def merge_linear(layer):
    merged = copy.deepcopy(layer.base)
    with torch.no_grad():
        merged.weight.add_((layer.b @ layer.a) * layer.factor)
    return merged


def merge_all(module):
    merged = copy.deepcopy(module)
    count = 0

    def visit(current):
        nonlocal count
        for name, child in list(current.named_children()):
            if isinstance(child, adapter.LoRALinear):
                setattr(current, name, merge_linear(child))
                count += 1
            else:
                visit(child)

    visit(merged)
    return merged, count


def run():
    import onnx
    import onnxruntime as ort
    w = adapter.weak
    protocol = w.read_json(adapter.DEST / 'protocol.json')
    w.verify_frozen_inputs(protocol, adapter.__file__, w.ROOT / 'ml/test_train_emotion_adapter.py')
    selection_path = adapter.DEST / 'selection.json'
    selection = w.read_json(selection_path)
    state_path = adapter.DEST / 'selected-adapter.pt'
    if w.sha256(state_path) != selection['adapter_sha256'] or selection['test_arrays_read'] is not False:
        raise ValueError('Frozen adapter selection changed')
    directory = adapter.DEST / 'exports'
    directory.mkdir(exist_ok=False)
    inputs = {**adapter.helper_receipts(adapter, w), str(selection_path): w.sha256(selection_path), str(state_path): w.sha256(state_path),
              str(adapter.DEST / 'protocol.json'): w.sha256(adapter.DEST / 'protocol.json')}
    frozen = {'script_sha256': w.sha256(__file__), 'tests_sha256': w.sha256(Path(__file__).with_name('test_export_emotion_adapter.py')), 'inputs': inputs}
    w.save_once(directory / 'protocol.json', frozen)
    sys.path.insert(0, str(w.OLD))
    import scale_train as shared
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(shared.CHECKPOINT, map_location='cpu', weights_only=True)
    if list(checkpoint['classes']) != w.CLASSES:
        raise ValueError('Class ordering changed')
    backbone = shared.timm.create_model(checkpoint['model_name'], pretrained=False, num_classes=7, **checkpoint.get('model_kwargs', {}))
    backbone.load_state_dict(checkpoint['model_state'], strict=True)
    with np.load(w.DEST / 'blend/selected-head.npz', allow_pickle=False) as archive:
        head = {k: archive[k] for k in archive.files}
    student = adapter.Student(backbone, head).eval()
    adapter.apply_state(student, torch.load(state_path, map_location='cpu', weights_only=True))
    merged, count = merge_all(student)
    if count != 2:
        raise ValueError('Expected precisely two merged LoRA modules')
    changed = [key for key, value in merged.backbone.state_dict().items() if not torch.equal(value, checkpoint['model_state'][key])]
    expected_changed = {'blocks.11.attn.qkv.weight', 'blocks.11.attn.proj.weight'}
    if set(changed) != expected_changed:
        raise ValueError('Unexpected backbone changes during merge')
    manifest = shared.data.old_manifest()
    store = shared.ImageStore()
    rows = {role: shared.eval_rows(role, manifest)[:14] for role in w.VAL}
    live_inputs = [(role, row['id'], shared.preprocess(store.image(row))[None]) for role in w.VAL for row in rows[role]]
    pt_outputs = []
    merge_checks = []
    with torch.inference_mode():
        for role, row_id, array in live_inputs:
            x = torch.from_numpy(array)
            before = student(x).numpy()
            after = merged(x).numpy()
            if not np.allclose(before, after, atol=3e-4, rtol=3e-4):
                raise ValueError('LoRA merge real-image parity mismatch')
            pt_outputs.append(before)
            merge_checks.append({'role': role, 'id': row_id, 'max_error': float(np.abs(before - after).max()), 'top1_agree': bool(before.argmax() == after.argmax())})
    target = directory / 'adapter-merged-fp32.onnx'
    torch.onnx.export(merged, torch.zeros(1, 3, 224, 224), str(target), input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17, dynamo=False)
    onnx.checker.check_model(str(target))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(str(target), sess_options=options, providers=['CPUExecutionProvider'])
    if [i.name for i in session.get_inputs()] != ['input'] or [i.name for i in session.get_outputs()] != ['logits']:
        raise ValueError('Export IO changed')
    checks = []
    for (role, row_id, array), expected in zip(live_inputs, pt_outputs, strict=True):
        actual = session.run(['logits'], {'input': array})[0]
        if not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=3e-4, rtol=3e-4):
            raise ValueError('ONNX real-image parity mismatch')
        checks.append({'role': role, 'id': row_id, 'max_error': float(np.abs(actual - expected).max()), 'top1_agree': bool(actual.argmax() == expected.argmax())})
    w.verify_frozen_inputs(frozen, __file__, Path(__file__).with_name('test_export_emotion_adapter.py'))
    w.verify_frozen_inputs(protocol, adapter.__file__, w.ROOT / 'ml/test_train_emotion_adapter.py')
    report = {'selected_epoch': selection['epoch'], 'path': str(target), 'sha256': w.sha256(target), 'bytes': target.stat().st_size,
              'n_real_validation_images': len(checks), 'merged_lora_modules': count, 'merged_backbone_weights_changed': changed,
              'all_other_original_backbone_tensors_unchanged': True, 'merge_checks': merge_checks, 'onnx_checks': checks,
              'merge_max_error': max(c['max_error'] for c in merge_checks), 'onnx_max_error': max(c['max_error'] for c in checks),
              'all_top1_agree': all(c['top1_agree'] for c in checks + merge_checks), 'onnxruntime': ort.__version__,
              'scope': 'full FP32 research candidate, validation-image parity only; historical model metrics remain PT evaluation; not deployed'}
    w.save_once(directory / 'parity.json', report)
    print({k: v for k, v in report.items() if k not in ('merge_checks', 'onnx_checks')}, flush=True)


if __name__ == '__main__':
    run()
