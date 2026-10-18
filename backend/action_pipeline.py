"""Evidence-first temporal segmentation, step assembly and provisional scoring.

Predictions are made without access to the expected step order. The rubric is
only consulted after independently observed action segments have been built.
"""

from __future__ import annotations

import math


def segment_actions(predictions, minimum_confidence=.75, minimum_duration=.6,
                    maximum_gap=.25, sample_period=.1):
    """Consecutive accepted predictions form segments; unknown samples break runs."""
    segments, run = [], []
    previous_time = -1.0

    def finish():
        if not run:
            return
        duration = len(run) * sample_period
        if duration + 1e-8 < minimum_duration:
            return
        segments.append({
            "id": f"action-{len(segments) + 1}",
            "actionId": run[0]["actionId"], "label": run[0]["label"],
            "start": round(run[0]["time"], 3),
            "end": round(run[-1]["time"] + sample_period, 3),
            "duration": round(duration, 3), "sampleCount": len(run),
            "confidence": round(sum(p["confidence"] for p in run) / len(run), 4),
        })

    for prediction in predictions:
        timestamp, confidence = prediction["time"], prediction["confidence"]
        if (not math.isfinite(timestamp) or not math.isfinite(confidence)
                or timestamp < 0 or timestamp <= previous_time or not 0 <= confidence <= 1):
            raise ValueError("Action predictions require increasing finite times and valid confidence")
        accepted = (prediction.get("accepted", True) and confidence >= minimum_confidence
                    and bool(prediction.get("actionId")))
        same_run = (run and accepted and prediction["actionId"] == run[-1]["actionId"]
                    and timestamp - run[-1]["time"] <= maximum_gap)
        if not same_run:
            finish()
            run = []
        if accepted:
            run.append(prediction)
        previous_time = timestamp
    finish()
    return segments


def assemble_steps(segments, rubric):
    """Find each step's required action sequence in observed chronological data.

Steps are searched independently of the standard step order, so swapped steps
remain visible. One observed segment can support at most one completed step.
"""
    used, steps = set(), []
    for definition in rubric["steps"]:
        requirements = definition["actions"]
        if not requirements:
            raise ValueError("Each step must require at least one semantic action")
        best = []
        for start in range(len(segments)):
            candidate = []
            for segment in segments[start:]:
                if segment["id"] in used:
                    continue
                if candidate and (segment["start"] - candidate[-1]["end"] > definition.get("maxGap", 10)
                                  or segment["end"] - candidate[0]["start"] > definition.get("maxSpan", 120)):
                    break
                if segment["actionId"] == requirements[len(candidate)]:
                    candidate.append(segment)
                    if len(candidate) == len(requirements):
                        break
            if len(candidate) > len(best):
                best = candidate
            if len(best) == len(requirements):
                break
        detected = len(best) == len(requirements)
        if detected:
            used.update(segment["id"] for segment in best)
        action_names = [rubric.get("actionLabels", {}).get(action, action) for action in requirements]
        steps.append({
            "id": definition["id"], "name": definition["name"], "detected": detected,
            "status": "correct" if detected else ("partial" if best else "not_observed"),
            "maxScore": definition["points"], "score": definition["points"] if detected else 0,
            "requiredActions": requirements, "missingActions": requirements[len(best):],
            "evidence": best, "start": best[0]["start"] if best else None,
            "end": best[-1]["end"] if best else None,
            "duration": round(sum(item["duration"] for item in best), 3),
            "confidence": round(sum(item["confidence"] for item in best) / len(best), 4) if best else None,
            "issue": None if detected else "尚无完整动作证据，需复核视频；不等于确认漏做",
            "scoreDetail": (f"要求：{' → '.join(action_names)}；已确认 {len(best)}/{len(requirements)}。"
                            + (f"关键动作证据完整，步骤完成分 {definition['points']}"
                               if detected else "动作证据不足，暂不计步骤完成分")),
        })
    return steps


def evaluate_actions(predictions, rubric, *, minimum_confidence=.75, total_samples=None):
    segments = segment_actions(predictions, minimum_confidence=minimum_confidence)
    sample_count = len(predictions) if total_samples is None else total_samples
    coverage = min(1, sum(s["sampleCount"] for s in segments) / max(1, sample_count))
    base = {
        "pipelineVersion": "action-step-score-v1", "actionSegments": segments,
        "recognitionCoverage": round(coverage, 4), "requiresReview": True,
        "overallScore": None, "completenessScore": None,
        "complianceScore": None, "operationScore": None, "safetyScore": None,
        "steps": [], "stepEvents": [], "deductions": [],
    }
    if rubric is None:
        return {**base, "scoringStatus": "unsupported",
                "summary": "此实验尚未配置语义动作模型与评分表，不能根据预设步骤自动生成分数。"}
    points = sum(step["points"] for step in rubric["steps"])
    if points != 100 or any(step["points"] <= 0 for step in rubric["steps"]):
        raise ValueError("Rubric must have positive step points totalling 100")
    steps = assemble_steps(segments, rubric)
    indices = {step["id"]: index for index, step in enumerate(steps)}
    events = sorted([
        {"stepId": step["id"], "name": step["name"], "start": step["start"],
         "end": step["end"], "actionIds": [item["id"] for item in step["evidence"]]}
        for step in steps if step["detected"]
    ], key=lambda item: item["start"])
    deductions = []
    for index, event in enumerate(events):
        earlier = [previous for previous in events[:index]
                   if indices[previous["stepId"]] > indices[event["stepId"]]]
        for previous in earlier:
            deductions.append({
                "code": "STEP_ORDER", "points": rubric.get("sequencePenalty", 5),
                "stepId": event["stepId"], "time": event["start"],
                "reason": f"视频中“{previous['name']}”先于“{event['name']}”完成，与评分表顺序不同",
            })
    sufficient = bool(segments) and coverage >= rubric.get("minimumCoverage", .5)
    completion = round(sum(step["detected"] for step in steps) / max(1, len(steps)) * 100)
    score = max(0, sum(step["score"] for step in steps) - sum(d["points"] for d in deductions))
    for step in steps:
        if any(d["stepId"] == step["id"] for d in deductions):
            step["status"] = "warning"
            step["issue"] = "步骤顺序与评分表不同，扣分列在总分明细中"
        if not sufficient:
            step["score"] = None
            step["scoreDetail"] = "视频动作证据覆盖不足，暂不评分"
    return {
        **base, "rubricId": rubric["id"], "rubric": rubric,
        "steps": steps, "stepEvents": events, "deductions": deductions,
        "overallScore": score if sufficient else None,
        "completenessScore": completion if sufficient else None,
        "scoringStatus": "provisional" if sufficient else "insufficient_evidence",
        "summary": (f"识别到 {len(segments)} 个动作片段，整合出 {len(events)} 个完整步骤；"
                    f"动作证据覆盖率 {coverage:.0%}。"
                    + ("当前为步骤完成与顺序的候选评分，操作细节仍需教师复核。" if sufficient
                       else "证据不足，暂不生成总分，请复核视频。")),
    }
