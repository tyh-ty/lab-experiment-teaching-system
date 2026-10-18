import unittest
from pathlib import Path
from unittest.mock import patch

from inference_runtime import create_cpu_session


class InferenceRuntimeTests(unittest.TestCase):
    def test_cpu_sessions_limit_threads_across_action_emotion_and_safety_models(self):
        with patch('onnxruntime.InferenceSession') as create:
            create_cpu_session(Path('model.onnx'))
        self.assertEqual(create.call_args.args, ('model.onnx',))
        self.assertEqual(create.call_args.kwargs['providers'], ['CPUExecutionProvider'])
        options = create.call_args.kwargs['sess_options']
        self.assertEqual(options.intra_op_num_threads, 2)
        self.assertEqual(options.inter_op_num_threads, 1)


if __name__ == '__main__':
    unittest.main()
