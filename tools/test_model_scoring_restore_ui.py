"""Live model scoring smoke: real upload, inference, playback and result restore."""

import json
from pathlib import Path
import re

import cv2
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/restore-model-scoring"
VIDEO = ROOT / "frontend/public/uploads/upload_1788780049534_pendulum_pose_input_10fps.mp4"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # The old FMP4 fixture is readable by OpenCV but not by browser Chromium.
    # Keep the same real footage in a browser-supported VP8 container.
    browser_video = OUTPUT / "pendulum.webm"
    capture = cv2.VideoCapture(str(VIDEO))
    writer = cv2.VideoWriter(str(browser_video), cv2.VideoWriter_fourcc(*"VP80"), capture.get(cv2.CAP_PROP_FPS),
                             (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    try:
        assert capture.isOpened() and writer.isOpened()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
    finally:
        capture.release()
        writer.release()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:5000/physics")
        page.wait_for_load_state("networkidle")
        page.get_by_role("button", name=re.compile("力学实验 - 单摆周期测量")).click()
        page.get_by_role("button", name=re.compile("预录实验分析")).click()
        page.locator("input[type=file]").set_input_files(str(browser_video))
        page.get_by_role("button", name="开始评估", exact=True).click()
        expect(page.get_by_role("heading", name="力学实验 - 单摆周期测量 · 自动评分")).to_be_visible(timeout=180000)
        expect(page.get_by_text("自动总分 / 100", exact=True)).to_be_visible()
        expect(page.get_by_text("系统自动打分：", exact=False).first).to_be_visible()
        recent = page.evaluate("JSON.parse(localStorage.getItem('last-experiment-evaluation:physics'))")
        response = page.request.get(f"http://127.0.0.1:5000/api/analysis-tasks/{recent['taskId']}")
        assert response.ok
        result = response.json()["result"]
        evaluation = result["experimentEvaluation"]
        assert evaluation["scoringMode"] == "automatic"
        assert isinstance(evaluation["overallScore"], (int, float))
        assert all(step["score"] is not None for step in evaluation["steps"])
        assert result["reviewRevision"] == 0
        page.screenshot(path=str(OUTPUT / "automatic-score-desktop.png"), full_page=True)
        replay = page.get_by_role("button", name=re.compile("回看 "))
        if replay.count():
            replay.first.click()
            page.wait_for_function("document.querySelector('video').readyState >= 2")
        page.reload()
        page.wait_for_load_state("networkidle")
        page.get_by_role("button", name="实验分析", exact=True).click()
        page.get_by_role("button", name="恢复上次实验评价", exact=True).click()
        expect(page.get_by_text("自动总分 / 100", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="使用模型重新评分", exact=True)).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
        page.screenshot(path=str(OUTPUT / "automatic-score-mobile.png"), full_page=True)
        assert not errors, errors
        (OUTPUT / "live-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"taskId": recent["taskId"], "overallScore": evaluation["overallScore"],
                          "steps": [(s["name"], s["score"]) for s in evaluation["steps"]],
                          "browserErrors": errors}, ensure_ascii=False))
        browser.close()


if __name__ == "__main__":
    main()
