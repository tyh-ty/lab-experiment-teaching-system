"""Live upload, experiment scoring, durable restore and model-inference smoke.

Start Flask on 5001 and Next on 5000. Uses a local 7s verification fixture;
this checks the application workflow, not recognition accuracy.
"""

import json
from pathlib import Path
import re

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/experiment-evaluation-verification"
VIDEO = OUTPUT / "smoke.webm"


def upload_and_evaluate(page, subject, experiment):
    page.goto(f"http://127.0.0.1:5000/{subject}")
    page.wait_for_load_state("networkidle")
    page.get_by_role("button", name=re.compile(re.escape(experiment))).click()
    page.get_by_role("button", name=re.compile("预录实验分析")).click()
    page.locator("input[type=file]").set_input_files(str(VIDEO))
    page.get_by_role("button", name="开始评估", exact=True).click()
    expect(page.get_by_role("heading", name=f"{experiment} · 步骤评价")).to_be_visible(
        timeout=180000
    )
    recent = page.evaluate(
        f"JSON.parse(localStorage.getItem('last-experiment-evaluation:{subject}'))"
    )
    assert recent["taskId"]
    return recent


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not VIDEO.is_file():
        raise FileNotFoundError(
            "Create output/experiment-evaluation-verification/smoke.webm before running this check"
        )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        recent = upload_and_evaluate(page, "physics", "电学实验 - 电路连接与测量")
        expect(page.get_by_text("待评分", exact=True)).to_be_visible()
        scores = page.locator('input[type="number"]')
        assert scores.count() == 6
        for score in scores.all():
            expect(score).to_have_value("")
            score.fill("0")
        page.locator("textarea").first.fill(
            "工作流验证：教师确认零分；此测试不评价实际电路操作"
        )
        page.get_by_role("checkbox").check()

        def verify_locked_save(route):
            if route.request.method != "POST":
                route.continue_()
                return
            response = route.fetch()
            assert all(field.is_disabled() for field in scores.all())
            expect(page.get_by_role("button", name="评价另一段视频")).to_be_disabled()
            route.fulfill(response=response)

        page.route("**/api/analysis-tasks/*", verify_locked_save)
        page.get_by_role("button", name="保存逐步评分").click()
        expect(page.get_by_text("逐步评分已保存。", exact=True)).to_be_visible()
        expect(page.get_by_text("教师复核总分 / 100", exact=True)).to_be_visible()
        response = page.request.get(
            f"http://127.0.0.1:5000/api/analysis-tasks/{recent['taskId']}"
        )
        persisted = response.json()["result"]
        assert persisted["experimentEvaluation"]["overallScore"] == 0
        assert persisted["reviewRevision"] == 1
        page.unroute("**/api/analysis-tasks/*", verify_locked_save)
        page.reload()
        page.wait_for_load_state("networkidle")
        page.get_by_role("button", name="实验分析", exact=True).click()
        page.get_by_role("button", name="恢复上次实验评价", exact=True).click()
        expect(
            page.get_by_role("heading", name="电学实验 - 电路连接与测量 · 步骤评价")
        ).to_be_visible()
        assert all(
            field.input_value() == "0"
            for field in page.locator('input[type="number"]').all()
        )
        page.screenshot(
            path=str(OUTPUT / "review-restored-desktop.png"), full_page=True
        )
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth + 2"
        )
        page.screenshot(path=str(OUTPUT / "review-restored-mobile.png"), full_page=True)

        page.set_viewport_size({"width": 1360, "height": 1000})
        modeled = upload_and_evaluate(page, "chemistry", "制作明矾")
        task = page.request.get(
            f"http://127.0.0.1:5000/api/analysis-tasks/{modeled['taskId']}"
        ).json()
        evaluation = task["result"]["experimentEvaluation"]
        assert not evaluation["modelInfo"].get("error"), evaluation["modelInfo"]
        assert evaluation["modelInfo"]["modelSha256"]
        assert evaluation["overallScore"] is None
        assert len(evaluation["steps"]) == 7
        page.wait_for_function(
            "document.querySelector('video').readyState >= 2", timeout=15000
        )
        page.locator("video").evaluate("(video) => { video.currentTime = 2; }")
        page.wait_for_function("document.querySelector('video').currentTime >= 1.9")
        page.screenshot(path=str(OUTPUT / "alum-model-evaluation.png"), full_page=True)
        assert not errors, errors
        (OUTPUT / "live-ui-result.json").write_text(
            json.dumps(
                {
                    "manualTaskId": recent["taskId"],
                    "modelTaskId": modeled["taskId"],
                    "zeroScorePreserved": True,
                    "restoredAfterReload": True,
                    "lockedWhileSaving": True,
                    "mobileOverflow": False,
                    "actualModelInference": True,
                    "modelInfo": evaluation["modelInfo"],
                    "pageErrors": errors,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        browser.close()
        print(
            "PASS: real upload, step review, zero score, durable restore, mobile layout, live model inference"
        )


if __name__ == "__main__":
    main()
