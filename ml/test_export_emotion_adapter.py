import unittest

import torch
from torch import nn

import export_emotion_adapter as export
from train_emotion_adapter import LoRALinear


class AdapterExportTests(unittest.TestCase):
    def test_merge_preserves_outputs_and_does_not_mutate_lora(self):
        torch.manual_seed(7)
        layer = LoRALinear(nn.Linear(5, 9), rank=2, alpha=4)
        with torch.no_grad():
            layer.b.normal_(std=.03)
        before = {k: v.clone() for k, v in layer.state_dict().items()}
        merged = export.merge_linear(layer)
        x = torch.randn(3, 4, 5)
        torch.testing.assert_close(merged(x), layer(x), rtol=1e-5, atol=1e-6)
        for key, value in layer.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_merge_all_removes_only_lora_modules(self):
        original = nn.Sequential(LoRALinear(nn.Linear(5, 7)), nn.ReLU(), LoRALinear(nn.Linear(7, 3)))
        merged, count = export.merge_all(original)
        self.assertEqual(count, 2)
        self.assertFalse(any(isinstance(m, LoRALinear) for m in merged.modules()))
        self.assertEqual(sum(isinstance(m, LoRALinear) for m in original.modules()), 2)
        torch.testing.assert_close(merged(torch.ones(2, 5)), original(torch.ones(2, 5)), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
