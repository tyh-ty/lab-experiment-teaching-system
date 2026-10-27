"""Bind independent video observations to a selected experiment's grading rubric.

Rubrics are explicit drafts. A classifier observation can propose evidence, but
only a teacher review awards points or confirms a step was not completed.
"""

from collections.abc import Sequence
import copy
import math
from typing import Any


def _step(
    identifier: str,
    name: str,
    points: int,
    labels: list[str],
    checks: list[str],
    after: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "id": identifier,
        "name": name,
        "maxScore": points,
        "acceptedLabels": labels,
        "qualityChecks": checks,
        "after": list(after),
    }


_PROTOCOLS = {
    "alum_preparation": (
        "制作明矾",
        [
            _step(
                "weigh",
                "原料称量",
                15,
                ["weighing"],
                ["核对称量读数与实验要求", "核对称量记录"],
            ),
            _step(
                "liquid",
                "加液与搅拌",
                15,
                ["liquid_stirring"],
                ["核对试剂身份、用量与搅拌操作"],
                ["weigh"],
            ),
            _step(
                "heat",
                "加热相关操作",
                15,
                ["heating"],
                ["核对加热方式、状态和操作规范"],
                ["liquid"],
            ),
            _step(
                "filter",
                "过滤与分离",
                20,
                ["filtration"],
                ["确认实际过滤过程，而非仅出现装置", "核对分离操作"],
                ["heat"],
            ),
            _step(
                "paper",
                "试纸操作与结果记录",
                10,
                ["ph_paper"],
                ["核对试纸使用、比色及记录"],
            ),
            _step(
                "solid",
                "固体收集与转移",
                15,
                ["solid_handling"],
                ["核对实际收集、转移与样品记录；外观不能证明纯度"],
            ),
            _step(
                "record",
                "实验数据与结果记录",
                10,
                [],
                ["核对原始数据、结果记录及教师要求"],
            ),
        ],
    ),
    "hydra_acid": (
        "探究酸对水螅的影响",
        [
            _step(
                "prepare", "材料与装片准备", 20, [], ["核对样本、试剂标识与实验准备"]
            ),
            _step(
                "pipette",
                "取样与滴加",
                25,
                ["pipette"],
                ["核对滴管使用、试剂身份及用量"],
            ),
            _step(
                "microscope",
                "显微镜下观察",
                25,
                ["microscope"],
                ["核对装片、调焦与有效观察"],
                ["pipette"],
            ),
            _step(
                "result",
                "现象与对照记录",
                30,
                ["screen_imaging"],
                ["核对前后或对照观察及记录；屏幕出现不等于效应已发生"],
            ),
        ],
    ),
    "hydra_anesthesia": (
        "利用硫酸镁粉末麻醉水螅",
        [
            _step("prepare", "样本与试剂准备", 20, [], ["核对样本及试剂标识"]),
            _step(
                "handle",
                "样本与工具操作",
                25,
                ["fine_tools"],
                ["核对实际处理操作；工具画面不能证明试剂加入"],
            ),
            _step(
                "microscope",
                "显微镜下观察",
                25,
                ["microscope"],
                ["核对装片、调焦与观察过程"],
                ["handle"],
            ),
            _step(
                "result",
                "状态判断与记录",
                30,
                ["screen_imaging"],
                ["由教师核对麻醉状态及观察记录，模型不确认麻醉成功"],
            ),
        ],
    ),
    "planaria_cutting": (
        "切割涡虫",
        [
            _step("prepare", "材料与工具准备", 20, [], ["核对样本、工具与操作区域"]),
            _step(
                "cut",
                "切割相关操作",
                40,
                ["fine_tools"],
                ["复核是否实际切割、位置及操作规范；工具动作仅提供线索"],
            ),
            _step("observe", "切割后样本观察", 20, [], ["核对切割后样本状态与处理"]),
            _step("record", "结果记录与整理", 20, [], ["核对结果记录与实验整理"]),
        ],
    ),
    "chromatography": (
        "色谱实验",
        [
            _step(
                "prepare", "样品与装置准备", 20, [], ["核对样品、装置及本次色谱方法"]
            ),
            _step(
                "column",
                "色谱柱相关操作",
                30,
                ["chromatography_column"],
                ["复核装柱、上样或分离过程；装置外观不证明全部完成"],
            ),
            _step(
                "tlc",
                "薄层板相关操作",
                25,
                [],
                ["当前模型无该类验证支持，点样与展开需教师回看"],
            ),
            _step(
                "record", "分离结果与记录", 25, [], ["核对实际分离结果、观察与数据记录"]
            ),
        ],
    ),
}


def build_protocol(
    experiment_id: str,
    *,
    experiment_name: str | None = None,
    steps: list[str | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("请选择实验")
    if experiment_id in _PROTOCOLS:
        name, rubric = copy.deepcopy(_PROTOCOLS[experiment_id])
        supported = True
    else:
        if not isinstance(steps, list) or not 1 <= len(steps) <= 50:
            raise ValueError("该实验需要提供 1–50 个明确步骤")
        names = [item.get("name") if isinstance(item, dict) else item for item in steps]
        if any(
            not isinstance(name, str) or not name.strip() or len(name) > 300
            for name in names
        ):
            raise ValueError("实验步骤名称无效")
        name = experiment_name or experiment_id
        if not isinstance(name, str) or len(name) > 300:
            raise ValueError("实验名称无效")
        points, remainder = divmod(100, len(names))
        rubric = [
            _step(
                f"step-{i + 1}",
                text.strip(),
                points + (i < remainder),
                [],
                ["教师根据本实验要求回看步骤完成情况与操作规范"],
            )
            for i, text in enumerate(names)
        ]
        supported = False
    return {
        "id": experiment_id,
        "name": name,
        "version": "experiment-rubric-v1",
        "rubricStatus": "draft_requires_teacher_confirmation",
        "inferenceSupported": supported,
        "steps": rubric,
    }


def _finite(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, float) and math.isfinite(value)
    )


def _validate_observations(observations: list[dict[str, Any]]) -> None:
    if not isinstance(observations, list):
        raise ValueError("动作证据必须为数组")
    seen = set()
    for row in observations:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or row["id"] in seen
            or not isinstance(row.get("label"), str)
            or not all(_finite(row.get(key)) for key in ("start", "end", "confidence"))
            or not 0 <= row["start"] < row["end"]
            or not 0 <= row["confidence"] <= 1
        ):
            raise ValueError("动作证据的编号、时间或置信度无效")
        seen.add(row["id"])


def evaluate_experiment(
    protocol: dict[str, Any],
    observations: list[dict[str, Any]],
    model_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_observations(observations)
    rows = []
    for step in protocol["steps"]:
        evidence = sorted(
            (
                copy.deepcopy(row)
                for row in observations
                if row["label"] in step["acceptedLabels"]
            ),
            key=lambda row: row["start"],
        )
        status = (
            "observed_candidate"
            if evidence
            else ("unobserved" if step["acceptedLabels"] else "manual_review")
        )
        reason = (
            "观察到相关动作候选，请结合本步骤标准复核"
            if evidence
            else "未观察到可靠证据，不能据此判定漏做"
            if step["acceptedLabels"]
            else "该评分项需教师回看，当前模型无法独立判断"
        )
        rows.append(
            {
                **copy.deepcopy(step),
                "status": status,
                "score": None,
                "evidence": evidence,
                "reason": reason,
            }
        )
    by_id = {row["id"]: row for row in rows}
    warnings = []
    for row in rows:
        for predecessor in row["after"]:
            before = by_id[predecessor]
            if (
                row["evidence"]
                and before["evidence"]
                and row["evidence"][0].get("decisionTime", row["evidence"][0]["start"])
                < before["evidence"][0].get(
                    "decisionTime", before["evidence"][0]["start"]
                )
            ):
                warnings.append(
                    f"疑似顺序异常：{row['name']}的候选早于{before['name']}；请核对视频是否完整及步骤草案"
                )
    relevant = {label for row in rows for label in row["acceptedLabels"]}
    return {
        "protocolId": protocol["id"],
        "experimentName": protocol["name"],
        "rubricVersion": protocol["version"],
        "rubricStatus": protocol["rubricStatus"],
        "inferenceSupported": protocol["inferenceSupported"],
        "modelInfo": model_info,
        "steps": rows,
        "orderWarnings": warnings,
        "unexpectedObservations": [
            copy.deepcopy(row)
            for row in observations
            if row["label"] not in relevant | {"unknown", "background"}
        ],
        "overallScore": None,
        "reviewedPoints": 0,
        "reviewedMaxPoints": 0,
        "pendingPoints": 100,
        "requiresReview": True,
    }


def apply_teacher_review(
    evaluation: dict[str, Any], reviews: list[dict[str, Any]]
) -> dict[str, Any]:
    if not isinstance(reviews, list) or len(reviews) > len(evaluation["steps"]):
        raise ValueError("逐步评分格式无效")
    result = copy.deepcopy(evaluation)
    by_id = {row["id"]: row for row in result["steps"]}
    seen = set()
    for review in reviews:
        if not isinstance(review, dict):
            raise ValueError("逐步评分格式无效")
        identifier, score = review.get("stepId"), review.get("score")
        if (
            not isinstance(identifier, str)
            or identifier not in by_id
            or identifier in seen
        ):
            raise ValueError("步骤不存在或重复")
        seen.add(identifier)
        row = by_id[identifier]
        if score is not None and (
            not _finite(score) or not 0 <= score <= row["maxScore"]
        ):
            raise ValueError(f"{row['name']}的分数应介于 0 与 {row['maxScore']} 之间")
        comment = review.get("comment", "")
        if not isinstance(comment, str) or len(comment) > 2000:
            raise ValueError("评分说明无效或过长")
        row["score"] = round(score, 2) if score is not None else None
        row["reviewComment"] = comment
        row["status"] = (
            "reviewed"
            if score is not None
            else "observed_candidate"
            if row["evidence"]
            else "unobserved"
            if row["acceptedLabels"]
            else "manual_review"
        )
    reviewed = [row for row in result["steps"] if row["score"] is not None]
    result["reviewedPoints"] = round(sum(row["score"] for row in reviewed), 2)
    result["reviewedMaxPoints"] = sum(row["maxScore"] for row in reviewed)
    result["pendingPoints"] = 100 - result["reviewedMaxPoints"]
    result["requiresReview"] = bool(result["pendingPoints"])
    result["overallScore"] = (
        None if result["requiresReview"] else result["reviewedPoints"]
    )
    return result
