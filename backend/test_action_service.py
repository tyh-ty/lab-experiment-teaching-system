import tempfile
import time
import unittest
from pathlib import Path

from flask import Flask

from action_service import create_action_blueprint
from task_store import TaskStore


class FakeRecognizer:
    def __init__(self, experiment_id):
        self.supported = experiment_id == 'mechanics'
        self.rubric = {'steps': [{'name': '测量摆长'}]}

    def analyze_video(self, path, progress=None):
        progress(50, '动作识别中')
        return {'overallScore': 0, 'steps': [], 'scoringStatus': 'provisional'}


class ActionServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / 'clip.mp4'
        self.video.write_bytes(b'test-video')
        self.tasks = TaskStore(self.root / 'tasks.db')

    def tearDown(self):
        self.temp.cleanup()

    def client(self, factory=FakeRecognizer, extra=None):
        app = Flask(__name__)
        app.register_blueprint(create_action_blueprint(self.tasks, uploads_root=self.root,
                               recognizer_factory=factory, extra_analysis=extra))
        return app.test_client()

    def wait_result(self, task_id):
        for _ in range(100):
            task = self.tasks.get(task_id)
            if task['status'] in ('completed', 'error'):
                return task
            time.sleep(.01)
        self.fail('Background task did not complete')

    def test_uploaded_video_runs_action_pipeline_and_preserves_zero(self):
        response = self.client().post('/api/analyze/action-steps', json={'videoPath': str(self.video), 'typeId': 'mechanics'})
        self.assertEqual(response.status_code, 202)
        task = self.wait_result(response.json['taskId'])
        self.assertEqual(task['status'], 'completed')
        self.assertEqual(task['result']['overallScore'], 0)

    def test_unsupported_experiment_has_no_rule_scoring_fallback(self):
        response = self.client().post('/api/analyze/action-steps', json={'videoPath': str(self.video), 'typeId': 'titration'})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json['code'], 'ACTION_MODEL_UNAVAILABLE')

    def test_arbitrary_local_files_cannot_be_submitted(self):
        response = self.client().post('/api/analyze/action-steps', json={'videoPath': __file__, 'typeId': 'mechanics'})
        self.assertEqual(response.status_code, 400)

    def test_invalid_body_returns_validation_error(self):
        for body in [[], {}, {'videoPath': [], 'typeId': 'mechanics'}]:
            self.assertEqual(self.client().post('/api/analyze/action-steps', json=body).status_code, 400)

    def test_changed_steps_cannot_relabel_a_trained_model(self):
        response = self.client().post('/api/analyze/action-steps', json={
            'videoPath': str(self.video), 'typeId': 'mechanics', 'keySteps': ['搅拌']})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json['code'], 'RUBRIC_MISMATCH')

    def test_model_failure_is_a_failed_task_not_a_grade(self):
        class Broken(FakeRecognizer):
            def analyze_video(self, *args, **kwargs):
                raise ValueError('模型加载失败')
        response = self.client(Broken).post('/api/analyze/action-steps', json={'videoPath': str(self.video), 'typeId': 'mechanics'})
        task = self.wait_result(response.json['taskId'])
        self.assertEqual(task['status'], 'error')
        self.assertIsNone(task['result'])

    def test_optional_safety_failure_is_visible_and_never_creates_safety_points(self):
        def broken(*args, **kwargs):
            raise ValueError('安全模型不可用')
        response = self.client(extra=broken).post('/api/analyze/action-steps', json={'videoPath': str(self.video), 'typeId': 'mechanics'})
        task = self.wait_result(response.json['taskId'])
        self.assertEqual(task['status'], 'completed')
        self.assertIn('安全模型不可用', task['result']['warnings'][0])
        self.assertNotIn('safetyScore', task['result'])


if __name__ == '__main__':
    unittest.main()
