"""Browser regressions for zero grades, uncertainty and evidence playback.

Start the frontend at localhost:5000 first. POST analysis is intercepted with
explicit report fixtures; upload and video playback use the real local app.
Run verify_action_video.py separately for actual model inference.
"""

import json
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def exercise(browser, score, screenshot, video):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    report = {
        'overallScore': score, 'completenessScore': 0 if score == 0 else None,
        'complianceScore': None, 'operationScore': None, 'safetyScore': None,
        'scoringStatus': 'provisional' if score == 0 else 'insufficient_evidence',
        'recognizedActions': [{'time': '2–4s', 'action': '记录数据', 'status': 'warning',
                               'detail': '模型候选', 'start': 2, 'end': 4}],
        'completedSteps': [], 'missingSteps': ['测量摆长与摆球直径'],
        'issues': [], 'suggestions': ['当前为候选评分'], 'summary': '动作证据评分测试',
        'scoreDetails': [{'name': '测量摆长与摆球直径', 'score': score, 'maxScore': 50,
                          'detail': '未找到完整测量动作证据',
                          'evidence': [{'label': '记录数据', 'start': 2, 'end': 4}]}],
        'rawSteps': [], 'deductions': [], 'recognitionCoverage': .8 if score == 0 else .2,
    }

    def analysis_route(route):
        if route.request.method == 'GET':
            route.fulfill(json={'experiments': [{'experimentId': 'mechanics', 'available': True}]})
        else:
            body = route.request.post_data_json
            assert body['typeId'] == 'mechanics'
            assert body['keySteps'][0] == '测量摆长与摆球直径'
            events = f'event: result\ndata: {json.dumps({"report": report, "steps": []}, ensure_ascii=False)}\n\nevent: done\ndata: {{}}\n\n'
            route.fulfill(content_type='text/event-stream', body=events)

    page.route('**/api/analyze', analysis_route)
    page.goto('http://127.0.0.1:5000/physics')
    page.wait_for_load_state('networkidle')
    page.get_by_role('button', name=re.compile('力学实验 - 单摆周期测量')).click()
    page.get_by_role('button', name=re.compile('预录实验分析')).click()
    page.locator('input[type=file]').set_input_files(str(video))
    page.get_by_role('button', name='开始评估').click()
    expect(page.get_by_text('总体评估结果', exact=True)).to_be_visible()
    expect(page.get_by_text('动作证据评分测试', exact=True)).to_be_visible()
    expect(page.get_by_text('视频证据回看', exact=True)).to_be_visible()
    expect(page.get_by_text('尚未确认完成的步骤', exact=True)).to_be_visible()
    assert page.locator('body').inner_text().count('待复核') >= 3
    if score == 0:
        expect(page.get_by_text('0 / 50 分', exact=True)).to_be_visible()
    page.get_by_role('button', name='回看片段', exact=True).click()
    player = page.locator('video').first
    page.wait_for_function("document.querySelector('video').readyState >= 2 && document.querySelector('video').duration >= 4")
    page.wait_for_function("document.querySelector('video').currentTime >= 1.9")
    assert player.evaluate('(video) => video.currentTime') <= 4.5
    page.screenshot(path=str(screenshot), full_page=True)
    assert not errors, errors
    page.close()


def main():
    output = ROOT / 'output/action-step-ui'
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as playwright:
        video = Path(directory) / 'browser-test.webm'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'VP80'), 10, (320, 240))
        for _ in range(50):
            writer.write(np.zeros((240, 320, 3), np.uint8))
        writer.release()
        browser = playwright.chromium.launch(headless=True)
        exercise(browser, 0, output / 'zero-grade.png', video)
        exercise(browser, None, output / 'pending-review.png', video)
        page = browser.new_page()
        page.route('**/api/analyze', lambda route: route.fulfill(json={'experiments': [{'experimentId': 'mechanics', 'available': True}]}))
        page.goto('http://127.0.0.1:5000/chemistry')
        page.wait_for_load_state('networkidle')
        page.get_by_role('button', name=re.compile('酸碱中和滴定')).click()
        expect(page.get_by_text(re.compile('当前实验尚无配套的语义动作模型'))).to_be_visible()
        browser.close()
    print('PASS: zero grade, pending review, evidence playback, unsupported experiment, no browser exceptions')


if __name__ == '__main__':
    main()
