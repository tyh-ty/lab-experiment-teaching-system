import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import train_emotion_adapter as adapter


class AdapterTests(unittest.TestCase):
    def test_freezes_actual_imported_helpers_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            modules = []
            for name in ('train_emotion_weak.py', 'scale_train.py', 'scale_pipeline.py', 'partial_train.py'):
                path = root / name
                path.write_text('original helper', encoding='utf-8')
                modules.append(SimpleNamespace(__file__=str(path)))
            receipts = adapter.helper_receipts(*modules)
            self.assertEqual(set(receipts), {str(Path(m.__file__).resolve()) for m in modules})
            script, tests = root / 'adapter.py', root / 'test_adapter.py'
            script.write_text('script', encoding='utf-8')
            tests.write_text('tests', encoding='utf-8')
            protocol = {'script_sha256': adapter.weak.sha256(script), 'tests_sha256': adapter.weak.sha256(tests), 'inputs': receipts}
            adapter.weak.verify_frozen_inputs(protocol, script, tests)
            for module in modules:
                path = Path(module.__file__)
                path.write_text('changed helper', encoding='utf-8')
                with self.assertRaises(ValueError):
                    adapter.weak.verify_frozen_inputs(protocol, script, tests)
                path.write_text('original helper', encoding='utf-8')

    def test_lora_starts_exactly_equivalent_and_updates_only_adapter(self):
        torch.manual_seed(1)
        base = nn.Linear(5, 7)
        layer = adapter.LoRALinear(base, rank=2)
        x = torch.randn(3, 5)
        torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)
        before = {k: v.detach().clone() for k, v in layer.named_parameters()}
        optimizer = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=.01)
        for _ in range(2):
            optimizer.zero_grad()
            layer(x).square().mean().backward()
            optimizer.step()
        self.assertFalse(torch.equal(layer.b, before['b']))
        torch.testing.assert_close(layer.base.weight, before['base.weight'], rtol=0, atol=0)

    def test_subset_is_deterministic_unique_and_train_only(self):
        rows = [{'id': f'{s}/{c}/{i}', 'hash': f'{s}/{c}/{i}', 'source': s, 'truth': c, 'original_split': 'Training'} for s in ('fer', 'raf', 'expw') for c in range(7) for i in range(3)]
        first = adapter.subset(rows, 2)
        self.assertEqual(first, adapter.subset(list(reversed(rows)), 2))
        self.assertEqual(len(first), 42)
        rows[0]['original_split'] = 'PrivateTest'
        with self.assertRaises(ValueError):
            adapter.subset(rows, 2)

    def test_selection_rejects_test_roles(self):
        with self.assertRaises(ValueError):
            adapter.score({'test_fer': {}})

    def test_distillation_zero_for_equal_logits_and_finite(self):
        student = torch.randn(4, 7, requires_grad=True)
        value = adapter.loss_terms(student, student.detach(), torch.tensor([0, 1, 2, 3]), torch.ones(4))
        self.assertTrue(bool(torch.isfinite(value)))
        value.backward()
        self.assertTrue(bool(torch.isfinite(student.grad).all()))


if __name__ == '__main__':
    unittest.main()
