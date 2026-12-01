"""Score a selected experiment automatically from recognized video actions.

A step the model recognized earns its points and a step it can recognize but did
not see earns zero. A step with a ``completion`` rule (the pendulum protocol) earns
points in proportion to how completely it was done instead of all-or-nothing. Steps the model cannot recognize stay out of the total, which
is scaled to the points it can assess. A teacher may override any step afterwards.
"""

from collections.abc import Sequence
import copy
import json
import logging
import math
from pathlib import Path
from typing import Any

_MODELS_ROOT = Path(__file__).resolve().parent / "models"
_REGISTRY_PATH = _MODELS_ROOT / "actions" / "registry.json"
_logger = logging.getLogger(__name__)
_REGISTRY_CACHE: dict[str, dict[str, Any]] | None = None


def _load_experiment_registry() -> dict[str, dict[str, Any]]:
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is not None:
        return _REGISTRY_CACHE
    try:
        data = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _REGISTRY_CACHE = {
                k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)
            }
            return _REGISTRY_CACHE
    except (OSError, ValueError) as exc:
        _logger.warning("Failed to load experiment registry %s: %s", _REGISTRY_PATH, exc)
    _REGISTRY_CACHE = {}
    return _REGISTRY_CACHE


def experiment_tier_for(experiment_id: str | None) -> str | None:
    if not isinstance(experiment_id, str) or not experiment_id:
        return None
    entry = _load_experiment_registry().get(experiment_id)
    tier = entry.get("tier") if isinstance(entry, dict) else None
    return tier if isinstance(tier, str) and tier else None


MIN_EVIDENCE_SECONDS = 1.0
MIN_USABLE_CONFIDENCE = 0.30
HIGH_CONFIDENCE_THRESHOLD = 0.75
MIN_REPEAT_DURATION_SECONDS = 0.5
ORDER_PENALTY = 5
# Evidence of one action separated by at least this gap counts as a separate repetition.
SEPARATE_REPEAT_GAP_SECONDS = 3.0
IGNORED_LABELS = {"unknown", "background"}
NO_MODEL_NOTE = "自定义实验还不能自动打分：模型不知道它的步骤对应哪些动作"
MODEL_FAILED_NOTE = "动作识别未完成，无法自动打分，请重新提交视频"
NOTHING_RECOGNIZED_NOTE = "视频里没有识别到可信动作，无法自动打分，请检查视频画面"

# ---------------------------------------------------------------------------
# Mapping from experiment → (default_model_dir, preferred_benchmark_key,
#                             fallback_benchmark_key, split_label)
# "default_model_dir" is the specialist that start-demo.cmd enables by default.
# These choices describe the pre-run protocol preview only.
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_FOR_EXP: dict[str, tuple[str, str, str, str]] = {
    # exp_id: (model_dir, primary_bm_key, fallback_bm_key, split_label)
    "parallelogram":  ("physics-force-v5-wave5", "confirm_v2_by_experiment", "extra_blind_by_experiment", "新 UP 主确认集"),
    "hooke_spring":   ("physics-force-v5-wave5", "confirm_v2_by_experiment", "extra_blind_by_experiment", "新 UP 主确认集"),
    "dna":            ("wetlab-v5-wave4",         "confirm_v2_by_experiment", "wave2_blind_by_experiment", "新 UP 主确认集"),
    "thermodynamics": ("wetlab-v5-wave4",         "confirm_v2_by_experiment", "wave2_blind_by_experiment", "新 UP 主确认集"),
    "titration":      ("wetlab-v5-wave4",         "confirm_v2_by_experiment", "wave2_blind_by_experiment", "新 UP 主确认集"),
    "microscope":     ("microscope-v5-wave5",     "confirm_v2_by_experiment", "extra_blind_by_experiment", "新 UP 主确认集"),
    "optics":         ("optics-v5-wave6",         "blind_by_experiment",      "",                          "未见盲测集"),
    "redox":          ("chem-v5-wave7",           "blind_by_experiment",      "",                          "未见盲测集"),
    "organic":        ("chem-v5-wave7",           "blind_by_experiment",      "",                          "未见盲测集"),
    "precipitation":  ("chem-v5-wave7",           "blind_by_experiment",      "",                          "未见盲测集"),
    "enzyme":         ("bio-v5-wave7",            "blind_by_experiment",      "",                          "未见盲测集"),
    "cell":           ("bio-v5-wave7",            "blind_by_experiment",      "",                          "未见盲测集"),
}

# Human-readable model labels for the accuracy note.
_MODEL_LABEL: dict[str, str] = {
    "physics-force-v5-wave5": "力学专项模型 v5（Wave 5 + V-JEPA 2）",
    "wetlab-v5-wave4":        "湿实验专项模型 v5（Wave 4 + V-JEPA 2）",
    "microscope-v5-wave5":    "显微镜专项模型 v5（Wave 5 + V-JEPA 2）",
    "optics-v5-wave6":        "光学专项模型 v5（Wave 6 + V-JEPA 2）",
    "chem-v5-wave7":          "化学专项模型 v5（Wave 7 + V-JEPA 2）",
    "bio-v5-wave7":           "生物专项模型 v5（Wave 7 + V-JEPA 2）",
}

# A protocol preview describes the local demo defaults. Completed assessments
# always resolve their evidence from the identity returned by inference.
NO_BENCHMARK_NOTE = "尚无与本次模型版本及实验匹配的离线评测。"
UNKNOWN_MODEL_NOTE = "缺少可核实的运行模型信息，无法引用本次模型的离线评测。"
UNIVERSAL_NOTE = "本次使用通用动作模型。"

# Both branches of the 2026-11-18 alpha=0.25 deployment were used in
# output/pendulum-specialist-20261108/round5/run/report-augdeploy.json.
_PENDULUM_FUSION_MANIFESTS = {
    "pendulum-round5": "829099b3012338a27e79cb8bde5b96ce9d61da8e745b68df92dfc5e19efbc325",
    "pendulum-round5-masked": "7d7ee9447780dea12da69109bc68a6af11e4eeeb39beec2908f3e209a4074229",
}


def _build_protocol_accuracy_note(experiment_id: str) -> str | None:
    cfg = _DEFAULT_MODEL_FOR_EXP.get(experiment_id)
    if cfg:
        directory = cfg[0]
        model_id = f"{directory}-vjepa2"
    elif experiment_id == "electricity":
        model_id = directory = "electricity-real33-b3d400-joint"
    elif experiment_id in _PROTOCOLS:
        return "准确率参考随本次实际运行的模型显示。"
    else:
        return None
    reference = accuracy_note_for_model(
        experiment_id, {"specialistModelId": model_id, "specialistDir": directory}
    )
    return f"本地演示默认配置参考 · {reference}"


def _step(
    identifier: str,
    name: str,
    points: int,
    labels: list[str],
    checks: list[str],
    after: Sequence[str] = (),
    completion: dict[str, Any] | None = None,
    heuristic_only: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "id": identifier,
        "name": name,
        "maxScore": points,
        "acceptedLabels": labels,
        "qualityChecks": checks,
        "after": list(after),
    }
    if completion is not None:
        step["completion"] = completion
    if heuristic_only:
        step["heuristicOnly"] = True
    return step


_PROTOCOLS = {
    "alum_preparation": (
        "制作明矾",
        [
            _step(
                "weigh",
                "原料称量",
                15,
                ["weigh"],
                ["核对称量读数与实验要求", "核对称量记录"],
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
            ),
            _step(
                "liquid",
                "加液与搅拌",
                15,
                ["stir_mix", "pour_transfer"],
                ["核对试剂身份、用量与搅拌操作"],
                ["weigh"],
                completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"},
            ),
            _step(
                "heat",
                "加热相关操作",
                15,
                ["heat"],
                ["核对加热方式、状态和操作规范"],
                ["liquid"],
                completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"},
            ),
            _step(
                "filter",
                "过滤与分离",
                20,
                ["filter"],
                ["确认实际过滤过程，而非仅出现装置", "核对分离操作"],
                ["heat"],
                completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"},
            ),
            _step(
                "paper",
                "试纸操作与结果记录",
                10,
                ["ph_paper"],
                ["核对试纸使用、比色及记录"],
                completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"},
            ),
            _step(
                "solid",
                "固体收集与转移",
                15,
                ["solid_handling"],
                ["核对实际收集、转移与样品记录；外观不能证明纯度"],
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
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
                ["drip_titrate"],
                ["核对滴管使用、试剂身份及用量"],
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
            ),
            _step(
                "microscope",
                "显微镜下观察",
                25,
                ["microscope_operate"],
                ["核对装片、调焦与有效观察"],
                ["pipette"],
                completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"},
            ),
            _step(
                "result",
                "现象与对照记录",
                30,
                ["observe_result"],
                ["核对前后或对照观察及记录；屏幕出现不等于效应已发生"],
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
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
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
            ),
            _step(
                "microscope",
                "显微镜下观察",
                25,
                ["microscope_operate"],
                ["核对装片、调焦与观察过程"],
                ["handle"],
                completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"},
            ),
            _step(
                "result",
                "状态判断与记录",
                30,
                ["observe_result"],
                ["由教师核对麻醉状态及观察记录，模型不确认麻醉成功"],
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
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
                completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"},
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
                ["chromatography"],
                ["复核装柱、上样或分离过程；装置外观不证明全部完成"],
                completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"},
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
    "mechanics": (
        "力学实验 - 单摆周期测量",
        [
            _step(
                "length",
                "测量摆长",
                25,
                ["measure_length"],
                ["读数是否正确需另行核对"],
                completion={"kind": "repeats", "full": 2, "noun": "测量"},
            ),
            _step(
                "diameter",
                "测量摆球直径",
                25,
                ["measure_diameter"],
                ["读数是否正确需另行核对"],
                completion={"kind": "duration", "fullSeconds": 5},
            ),
            _step(
                "release",
                "释放摆球并开始计时",
                20,
                ["release_timing"],
                ["摆角是否小于 5° 模型无法判断"],
                ["length"],
                completion={"kind": "followed_by", "step": "observe", "withinSeconds": 3, "partial": 0.5},
            ),
            _step(
                "observe",
                "观察摆动并累计计时",
                20,
                ["observe_timing"],
                ["是否计满 30 个周期模型无法判断"],
                ["release"],
                # about 30 periods of a ~1 m pendulum (T ~ 2 s)
                completion={"kind": "duration", "fullSeconds": 60},
            ),
            _step(
                "record",
                "记录实验数据",
                10,
                ["write_record"],
                ["数据和计算是否正确模型无法判断"],
                ["observe"],
                completion={"kind": "duration", "fullSeconds": 3},
            ),
        ],
    ),
    "parallelogram": (
        "验证力的平行四边形定则",
        [
            _step("setup", "固定白纸与橡皮条", 20, ["handle_equipment"], ["结点位置是否正确需另行核对"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("pull", "用测力计把橡皮条拉到结点", 40, ["pull_scale"], ["拉到同一结点、读数是否正确模型无法判断"], ["setup"], completion={"kind": "repeats", "full": 2, "noun": "拉测力计", "mode": "graded"}),
            _step("draw", "记录并绘制力的图示", 40, ["write_record"], ["作图是否正确模型无法判断"], ["pull"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
        ],
    ),
    "hooke_spring": (
        "探究弹簧弹力与形变量的关系",
        [
            _step("setup", "安装弹簧与刻度尺", 20, ["handle_equipment"], ["竖直和对零是否正确需另行核对"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("hang", "逐次挂上槽码", 40, ["hang_weight"], ["槽码数量模型无法判断"], ["setup"], completion={"kind": "repeats", "full": 2, "noun": "挂槽码", "mode": "graded"}),
            _step("read", "读数并记录", 40, ["read_instrument", "write_record"], ["读数和计算是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
        ],
    ),
    "electricity": (
        "电学实验 - 电路连接与测量",
        [
            _step("wire", "连接电路", 40, ["wire_connect", "handle_equipment"], ["接线和量程是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("adjust", "调节仪器", 20, ["adjust_instrument"], ["调节是否合理需另行核对"], ["wire"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("read", "读取电表数据", 25, ["read_instrument"], ["读数是否正确模型无法判断"], ["wire"], completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"}),
            _step("record", "记录数据", 15, ["write_record"], ["数据是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 4, "mode": "graded"}),
        ],
    ),
    "optics": (
        "光学实验 - 折射率测量",
        [
            _step("place", "放置玻璃砖", 20, ["handle_equipment"], ["描边是否准确需另行核对"], completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"}),
            _step("pin", "插针确定光线", 40, ["insert_pin"], ["大头针是否共线模型无法判断"], ["place"], completion={"kind": "repeats", "full": 2, "noun": "插针", "mode": "graded"}),
            _step("draw", "连线测角并计算", 40, ["write_record", "read_instrument"], ["角度和结果是否正确模型无法判断"], ["pin"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
        ],
    ),
    "thermodynamics": (
        "热学实验 - 比热容测量",
        [
            _step("weigh", "称量样品和水", 20, ["weigh"], ["质量读数是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("heat", "加热样品", 30, ["heat"], ["加热温度模型无法判断"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("mix", "倒入量热器混合", 20, ["pour_transfer", "stir_mix"], ["操作是否迅速模型无法判断"], ["heat"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("read", "读取温度", 30, ["read_instrument"], ["读数是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"}),
        ],
    ),
    "titration": (
        "酸碱中和滴定",
        [
            _step("prepare", "准备滴定管与待测液", 30, ["pour_transfer", "handle_equipment"], ["排气泡和调零模型无法判断"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("titrate", "进行滴定", 40, ["drip_titrate"], ["半滴操作和终点模型无法判断"], ["prepare"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("read", "读取刻度", 15, ["read_instrument"], ["读数是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 4, "mode": "graded"}, heuristic_only=True),
            _step("record", "记录数据", 15, ["write_record"], ["数据是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 4, "mode": "graded"}, heuristic_only=True),
        ],
    ),
    "redox": (
        "氧化还原反应",
        [
            _step("add", "量取并加入试剂", 50, ["drip_titrate", "pour_transfer"], ["试剂和用量模型无法判断"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("observe", "观察反应现象", 30, ["observe_result"], ["现象是否正确模型无法判断"], ["add"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("record", "记录现象", 20, ["write_record"], ["记录内容模型无法判断"], completion={"kind": "duration", "fullSeconds": 4, "mode": "graded"}),
        ],
    ),
    "precipitation": (
        "沉淀反应实验",
        [
            _step("add", "加入溶液", 40, ["pour_transfer", "drip_titrate"], ["试剂和用量模型无法判断"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("observe", "观察沉淀", 30, ["observe_result"], ["沉淀颜色和形态模型无法判断"], ["add"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("filter", "过滤分离", 30, ["filter"], ["过滤操作是否规范需另行核对"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
        ],
    ),
    "organic": (
        "有机合成实验 - 乙酸乙酯制备",
        [
            _step("assemble", "组装与操作装置", 20, ["handle_equipment"], ["装置是否正确需另行核对"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("add", "加入反应物", 30, ["pour_transfer"], ["加入顺序和用量模型无法判断"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("heat", "加热反应", 30, ["heat"], ["加热条件模型无法判断"], ["add"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("collect", "观察与收集产物", 20, ["observe_result"], ["产物是否合格模型无法判断"], ["heat"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
        ],
    ),
    "microscope": (
        "显微镜操作 - 细胞观察",
        [
            _step("prepare", "取镜与放置玻片", 20, ["handle_equipment"], ["取放是否规范需另行核对"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("operate", "调节并观察", 50, ["microscope_operate"], ["是否对焦成功模型无法判断"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("image", "显微图像", 15, ["observe_result"], ["图像质量模型无法判断"], completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"}, heuristic_only=True),
            _step("draw", "绘图记录", 15, ["write_record"], ["绘图是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"}, heuristic_only=True),
        ],
    ),
    "dna": (
        "DNA提取实验",
        [
            _step("mix", "研磨与混合", 20, ["stir_mix"], ["研磨是否充分模型无法判断"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("add", "加入试剂", 20, ["pour_transfer"], ["试剂和用量模型无法判断"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("filter", "过滤分离", 20, ["filter"], ["过滤是否规范需另行核对"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("heat", "水浴加热", 20, ["heat"], ["温度和时间模型无法判断"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("observe", "观察结果", 20, ["observe_result"], ["是否提取成功模型无法判断"], completion={"kind": "duration", "fullSeconds": 5, "mode": "graded"}),
        ],
    ),
    "cell": (
        "植物细胞质壁分离及复原",
        [
            _step("mount", "制作临时装片", 25, ["fine_tools", "handle_equipment"], ["装片质量需另行核对"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("drip", "滴加溶液", 25, ["drip_titrate"], ["试剂和引流操作模型无法判断"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("operate", "显微镜操作", 25, ["microscope_operate"], ["是否对焦成功模型无法判断"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("observe", "观察分离和复原现象", 25, ["observe_result"], ["现象是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
        ],
    ),
    "enzyme": (
        "探究温度对酶活性的影响",
        [
            _step("add", "加入酶和底物", 35, ["drip_titrate", "pour_transfer"], ["试剂和用量模型无法判断"], completion={"kind": "duration", "fullSeconds": 8, "mode": "graded"}),
            _step("heat", "控制温度", 25, ["heat"], ["温度是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 10, "mode": "graded"}),
            _step("handle", "操作试管", 15, ["handle_equipment"], ["操作是否规范需另行核对"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
            _step("observe", "观察并记录", 25, ["observe_result", "write_record"], ["结果是否正确模型无法判断"], completion={"kind": "duration", "fullSeconds": 6, "mode": "graded"}),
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
        "version": "experiment-auto-score-v3",
        "rubricStatus": "draft",
        "experimentTier": experiment_tier_for(experiment_id),
        "inferenceSupported": supported,
        "accuracyNote": _build_protocol_accuracy_note(experiment_id),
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


def _scoring_note(
    protocol: dict[str, Any],
    observations: list[dict[str, Any]],
    model_info: dict[str, Any] | None,
) -> str | None:
    """Explain why no score can be given; a failed run must never read as zero."""
    if not protocol["inferenceSupported"]:
        return NO_MODEL_NOTE
    if model_info and model_info.get("error"):
        return MODEL_FAILED_NOTE
    if all(row["label"] in IGNORED_LABELS for row in observations):
        return NOTHING_RECOGNIZED_NOTE
    return None


def _half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _repeats(evidence: list[dict[str, Any]], *, min_cluster_seconds: float = 0.0) -> int:
    if not evidence:
        return 0
    clusters: list[list[dict[str, Any]]] = []
    last_end: float | None = None
    for row in evidence:
        if last_end is None or row["start"] - last_end >= SEPARATE_REPEAT_GAP_SECONDS:
            clusters.append([row])
        else:
            clusters[-1].append(row)
        last_end = row["end"] if last_end is None else max(last_end, row["end"])
    if min_cluster_seconds <= 0.0:
        return len(clusters)
    return sum(1 for cluster in clusters if _merged_duration(cluster) >= min_cluster_seconds)


def _usable_evidence(
    evidence: list[dict[str, Any]],
    *,
    graded: bool,
    min_confidence: float = MIN_USABLE_CONFIDENCE,
) -> list[dict[str, Any]]:
    if not graded:
        return evidence
    return [row for row in evidence if float(row.get("confidence", 0.0)) >= min_confidence]


def _merged_duration(evidence: list[dict[str, Any]]) -> float:
    """Compute union duration across overlapping or adjacent intervals."""
    if not evidence:
        return 0.0
    intervals = sorted((float(row["start"]), float(row["end"])) for row in evidence)
    total = 0.0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def _high_confidence_ratio(evidence: list[dict[str, Any]]) -> float:
    """Fraction of effective duration covered by high-confidence evidence."""
    total = _merged_duration(evidence)
    if total <= 1e-9:
        return 0.0
    high = [row for row in evidence if float(row.get("confidence", 0.0)) >= HIGH_CONFIDENCE_THRESHOLD]
    return min(1.0, _merged_duration(high) / total)


def _step_order_ratio(
    step: dict[str, Any],
    evidence: list[dict[str, Any]],
    evidence_by_step: dict[str, list[dict[str, Any]]],
    *,
    graded_steps: set[str] | None = None,
    min_confidence: float = MIN_USABLE_CONFIDENCE,
) -> tuple[float | None, int, int, int]:
    """Return (ratio_or_None, satisfied_count, missing_predecessor_count, total_predecessors)."""
    predecessors = step.get("after") or []
    if not predecessors:
        return None, 0, 0, 0
    if not evidence:
        return 0.0, 0, len(predecessors), len(predecessors)
    cur_t = evidence[0].get("decisionTime", evidence[0]["start"])
    satisfied = 0
    missing = 0
    for pred_id in predecessors:
        pred_raw = evidence_by_step.get(pred_id) or []
        pred_ev = _usable_evidence(
            pred_raw,
            graded=(graded_steps is None or pred_id in graded_steps),
            min_confidence=min_confidence,
        )
        if _merged_duration(pred_ev) < MIN_EVIDENCE_SECONDS:
            missing += 1
            continue
        pred_t = pred_ev[0].get("decisionTime", pred_ev[0]["start"])
        if cur_t >= pred_t:
            satisfied += 1
    return satisfied / len(predecessors), satisfied, missing, len(predecessors)


def _graded_completion_score(
    step: dict[str, Any],
    evidence: list[dict[str, Any]],
    seconds: float,
    evidence_by_step: dict[str, list[dict[str, Any]]],
    *,
    graded_steps: set[str] | None = None,
    min_confidence: float = MIN_USABLE_CONFIDENCE,
) -> tuple[int, str, dict[str, Any]]:
    """Multi-dimensional graded scoring: presence (30%) + adequacy (50%/60%) + reliability (10%*A) + order (10%)."""
    rule, maximum = step["completion"], step["maxScore"]
    kind = rule["kind"]
    if kind == "duration":
        target = float(rule["fullSeconds"])
        adequacy = min(1.0, seconds / target)
        adequacy_note = f"{seconds:.1f}/{target:g}秒"
    elif kind == "repeats":
        count = _repeats(evidence, min_cluster_seconds=MIN_REPEAT_DURATION_SECONDS)
        target = float(rule["full"])
        adequacy = min(1.0, count / target)
        adequacy_note = f"{count}/{int(target)}次{rule.get('noun', '')}"
    else:
        raise ValueError(f"Unsupported graded completion rule: {kind}")

    reliability = _high_confidence_ratio(evidence)
    has_after = bool(step.get("after"))
    order_ratio, order_ok_count, order_missing_count, order_total_count = _step_order_ratio(
        step, evidence, evidence_by_step, graded_steps=graded_steps, min_confidence=min_confidence
    )

    w_presence = 0.30
    w_reliability = 0.10
    if has_after:
        w_adequacy = 0.50
        w_order = 0.10
        order_pts = maximum * w_order * (order_ratio or 0.0)
    else:
        w_adequacy = 0.60
        w_order = 0.0
        order_pts = 0.0

    presence_pts = maximum * w_presence
    adequacy_pts = maximum * w_adequacy * adequacy
    reliability_pts = maximum * w_reliability * adequacy * reliability
    raw_total = presence_pts + adequacy_pts + reliability_pts + order_pts

    fully_qualified = (
        adequacy >= 1.0 - 1e-9
        and reliability >= 1.0 - 1e-9
        and (not has_after or (order_ratio is not None and order_ratio >= 1.0 - 1e-9))
    )
    score = min(maximum, _half_up(raw_total))
    if not fully_qualified and maximum >= 1 and score >= maximum:
        score = maximum - 1

    parts = [
        f"存在 {presence_pts:.1f}",
        f"充分度 {adequacy_pts:.1f}（{adequacy_note}）",
        f"可靠性 {reliability_pts:.1f}（高置信占比 {round(reliability * 100)}%）",
    ]
    if has_after:
        if order_ok_count == order_total_count:
            order_desc = "正确"
        elif order_missing_count == order_total_count:
            order_desc = "缺少有效前置证据"
        else:
            order_desc = f"满足 {order_ok_count}/{order_total_count}"
        parts.append(f"顺序 {order_pts:.1f}（{order_desc}）")
    reason = f"分级评分：{' + '.join(parts)} = {score}/{maximum} 分"
    breakdown = {
        "presence": round(presence_pts, 2),
        "adequacy": round(adequacy_pts, 2),
        "adequacyRatio": round(adequacy, 4),
        "reliability": round(reliability_pts, 2),
        "highConfidenceRatio": round(reliability, 4),
        "order": round(order_pts, 2) if has_after else None,
        "orderRatio": round(order_ratio, 4) if has_after and order_ratio is not None else None,
    }
    return score, reason, breakdown


def _completion_score(
    step: dict[str, Any],
    evidence: list[dict[str, Any]],
    seconds: float,
    evidence_by_step: dict[str, list[dict[str, Any]]],
) -> tuple[int, str]:
    rule, maximum = step["completion"], step["maxScore"]
    if rule["kind"] == "duration":
        score = _half_up(maximum * min(1.0, seconds / rule["fullSeconds"]))
        return score, f"识别到相关动作共 {seconds:.1f} 秒（满分需 {rule['fullSeconds']:g} 秒），得 {score} 分"
    if rule["kind"] == "repeats":
        count = _repeats(evidence)
        score = _half_up(maximum * min(1.0, count / rule["full"]))
        return score, f"识别到 {count} 次{rule['noun']}（满分需 {rule['full']} 次），得 {score} 分"
    if rule["kind"] == "followed_by":
        within = rule["withinSeconds"]
        follow = evidence_by_step.get(rule["step"], [])
        followed = any(
            -within <= after["start"] - row["end"] <= within for row in evidence for after in follow
        )
        if followed:
            return maximum, f"识别到相关动作，且之后 {within:g} 秒内开始观察计时，得满分"
        score = _half_up(maximum * rule["partial"])
        return score, f"识别到相关动作，但之后 {within:g} 秒内没有接着观察计时，得 {score} 分"
    raise ValueError(f"Unknown completion rule: {rule['kind']}")


def _score_step(
    step: dict[str, Any],
    evidence: list[dict[str, Any]],
    scoring_note: str | None,
    evidence_by_step: dict[str, list[dict[str, Any]]] | None = None,
    *,
    graded_steps: set[str] | None = None,
    min_confidence: float = MIN_USABLE_CONFIDENCE,
) -> tuple[str, int | None, str, dict[str, Any] | None]:
    if not step["acceptedLabels"]:
        return "not_assessable", None, "模型不能识别这一步，不计入总分", None
    if scoring_note:
        return "not_scored", None, scoring_note, None
    completion = step.get("completion")
    if isinstance(completion, dict) and completion.get("kind") == "teacher_confirm":
        # Legacy teacher_confirm specs are non-blocking: score automatically from evidence
        # while keeping the step flagged as heuristicOnly.
        completion = None
    is_graded = bool(completion and completion.get("mode") == "graded")
    usable = _usable_evidence(evidence, graded=is_graded, min_confidence=min_confidence)
    seconds = _merged_duration(usable)
    if seconds < MIN_EVIDENCE_SECONDS:
        return "auto_scored", 0, "未识别到可靠的相关动作，记 0 分", None
    if completion:
        if is_graded:
            score, reason, breakdown = _graded_completion_score(
                step,
                usable,
                seconds,
                evidence_by_step or {},
                graded_steps=graded_steps,
                min_confidence=min_confidence,
            )
            return "auto_scored", score, reason, breakdown
        score, reason = _completion_score(step, usable, seconds, evidence_by_step or {})
        return "auto_scored", score, reason, None
    return "auto_scored", step["maxScore"], f"识别到相关动作共 {seconds:.1f} 秒，得满分", None


def _with_totals(result: dict[str, Any]) -> dict[str, Any]:
    scored = [row for row in result["steps"] if row["score"] is not None]
    points = round(sum(row["score"] for row in scored), 2)
    maximum = sum(row["maxScore"] for row in scored)
    penalty = result.get("orderPenalty") or 0
    if scored and all(row["status"] == "reviewed" for row in scored):
        penalty = 0
    return {
        **result,
        "scoredPoints": points,
        "scoredMaxPoints": maximum,
        "pendingPoints": 100 - maximum,
        "overallScore": max(0, round(points / maximum * 100) - penalty)
        if maximum
        else None,
    }


def _percent(value: float) -> str:
    if not _finite(value) or not 0 <= value <= 1:
        raise ValueError("benchmark metric outside [0, 1]")
    return f"{value:.2%}"


def _step_metrics_note(model: str, split: str, metrics: dict[str, float]) -> str:
    names = (("window_acc", "窗口准确率"), ("grounded_step", "步骤判断一致率（含正确判无）"),
             ("f1@0.25", "F1@0.25"), ("f1@0.50", "F1@0.50"))
    fields = [f"{name} {_percent(metrics[key])}" for key, name in names if key in metrics]
    if "window_acc" not in metrics:
        return NO_BENCHMARK_NOTE
    return f"{model} · {split} · {'、'.join(fields)}（离线评测参考）"


def accuracy_note_for_model(experiment_id: str | None, model_info: dict[str, Any] | None) -> str | None:
    """Resolve only benchmark rows attributable to the run's recorded model."""
    if not isinstance(experiment_id, str) or experiment_id not in _PROTOCOLS:
        return None
    if not isinstance(model_info, dict) or model_info.get("error"):
        return UNKNOWN_MODEL_NOTE
    spec_id = model_info.get("specialistModelId")
    if spec_id == "universal":
        return UNIVERSAL_NOTE + NO_BENCHMARK_NOTE
    if not spec_id and experiment_id == "mechanics" and model_info.get("mode") in ("pendulum_fusion", "pendulum_round5"):
        if (model_info.get("mode") == "pendulum_fusion" and model_info.get("fusionAlpha") == 0.25
                and model_info.get("manifestHashes") == _PENDULUM_FUSION_MANIFESTS):
            return "单摆融合模型 · 同场留出 4 条，动作窗口准确率 96.64%；既有公开基准 6 条，66.53%（离线评测参考）"
        return "本次使用单摆专项模型。" + NO_BENCHMARK_NOTE
    if not isinstance(spec_id, str) or not spec_id:
        return UNKNOWN_MODEL_NOTE
    directory = model_info.get("specialistDir")
    if not isinstance(directory, str) or not directory or Path(directory).name != directory or directory in (".", ".."):
        return NO_BENCHMARK_NOTE

    try:
        manifest = json.loads((_MODELS_ROOT / directory / "DEPLOYMENT.json").read_text(encoding="utf-8"))
        if manifest.get("model_id") != spec_id:
            return NO_BENCHMARK_NOTE
        benchmarks = manifest["benchmarks"]
        cfg = _DEFAULT_MODEL_FOR_EXP.get(experiment_id)
        if cfg and directory == cfg[0] and spec_id == f"{directory}-vjepa2":
            _, primary, extra, split = cfg
            metrics = benchmarks.get(primary, {}).get(experiment_id)
            if metrics is None and extra:
                metrics = benchmarks.get(extra, {}).get(experiment_id)
                split = "留出评测集"
            if metrics:
                return _step_metrics_note(_MODEL_LABEL[directory], split, metrics)

        if spec_id == directory == "electricity-real33-b3d400-joint" and experiment_id == "electricity":
            first = benchmarks["blind_v1_5videos"]
            second = benchmarks["blind_v2_3videos"]
            return (
                f"电学专用模型 (Real33+Sim400) · Blind v1（5 条）的窗口准确率 {_percent(first['window_acc'])}、"
                f"接线 F1 {_percent(first['wire_f1'])}、调节 F1 {_percent(first['adjust_f1'])}；"
                f"Blind v2（3 条）的窗口准确率 {_percent(second['window_acc'])}（离线评测参考）"
            )
        if spec_id == "physics-force-wave3c-heads" and directory == "physics-force-specialist":
            if experiment_id in ("parallelogram", "hooke_spring"):
                row = benchmarks[f"{experiment_id}_3videos"]
                action, metric = (("拉测力计", "pull_scale") if experiment_id == "parallelogram" else ("挂钩码", "hang_weight"))
                return _step_metrics_note(
                    f"力学专用模型 · {action} F1 {_percent(row[f'{metric}_f1_wave3c'])}", "3 条留出视频", row["wave3c_viterbi_o1"]
                )
        if spec_id == "wetlab-wave2-heads" and directory == "wetlab-specialist":
            names = {"dna": "DNA 提取", "thermodynamics": "热学比热容", "titration": "酸碱滴定"}
            if experiment_id in names:
                row = benchmarks[f"{experiment_id}_blind_2videos"]["after_viterbi_o1"]
                return _step_metrics_note(f"湿实验专用模型（{names[experiment_id]}）", "2 条留出视频", row)
        if (spec_id == "microscope-wave3-heads" and directory == "microscope-specialist"
                and experiment_id == "microscope"):
            row = benchmarks["microscope_blind_2videos"]["after_viterbi_o1"]
            return _step_metrics_note("显微镜专用模型", "2 条留出视频", row)
        if directory in ("universal-v4", "universal-v5") and spec_id.startswith(directory):
            primary = benchmarks.get("confirm_v2_by_experiment", {}).get(experiment_id)
            extra = benchmarks.get("extra_blind_by_experiment", {}).get(experiment_id)
            if primary or extra:
                label = " · V-JEPA 2" if directory == "universal-v5" else ""
                return _step_metrics_note(
                    f"统一动作模型（{spec_id}{label}）", "新拍摄者确认集" if primary else "留出评测集",
                    primary or extra,
                )
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        _logger.warning("Invalid benchmark for %s / %s: %s", spec_id, experiment_id, exc)
    return NO_BENCHMARK_NOTE


def _resolve_min_usable_confidence(value: float | None) -> float:
    if value is None:
        return MIN_USABLE_CONFIDENCE
    if not _finite(value) or not 0.10 <= float(value) <= 0.90:
        raise ValueError("最低可用证据置信度阈值必须介于 0.10 与 0.90 之间")
    return float(value)


def evaluate_experiment(
    protocol: dict[str, Any],
    observations: list[dict[str, Any]],
    model_info: dict[str, Any] | None = None,
    *,
    min_usable_confidence: float | None = None,
) -> dict[str, Any]:
    _validate_observations(observations)
    effective_min_conf = _resolve_min_usable_confidence(
        min_usable_confidence if min_usable_confidence is not None else protocol.get("minUsableConfidence")
    )
    scoring_note = _scoring_note(protocol, observations, model_info)
    rows = []
    evidence_by_step = {
        step["id"]: sorted(
            (
                copy.deepcopy(row)
                for row in observations
                if row["label"] in step["acceptedLabels"]
            ),
            key=lambda row: row["start"],
        )
        for step in protocol["steps"]
    }
    graded_steps = {
        step["id"]
        for step in protocol["steps"]
        if isinstance(step.get("completion"), dict) and step["completion"].get("mode") == "graded"
    }
    for step in protocol["steps"]:
        evidence = evidence_by_step[step["id"]]
        status, score, reason, breakdown = _score_step(
            step,
            evidence,
            scoring_note,
            evidence_by_step,
            graded_steps=graded_steps,
            min_confidence=effective_min_conf,
        )
        row_data = {
            **copy.deepcopy(step),
            "status": status,
            "score": score,
            "evidence": evidence,
            "reason": reason,
        }
        if step.get("heuristicOnly") or (
            isinstance(step.get("completion"), dict)
            and step["completion"].get("kind") == "teacher_confirm"
        ):
            row_data["heuristicOnly"] = True
        if breakdown is not None:
            row_data["scoreBreakdown"] = breakdown
        rows.append(row_data)
    alignment_steps = (
        model_info["stepAlignment"]["steps"]
        if protocol.get("id") == "mechanics"
        and isinstance(model_info, dict)
        and isinstance(model_info.get("stepAlignment"), dict)
        and isinstance(model_info["stepAlignment"].get("steps"), dict)
        else None
    )
    if alignment_steps:
        for row in rows:
            if not row["evidence"]:
                continue
            aligned = alignment_steps.get(row["id"])
            hint = aligned.get("hint") if isinstance(aligned, dict) else None
            if isinstance(hint, str) and hint.strip() and hint not in row["qualityChecks"]:
                row["qualityChecks"].append(hint)
    by_id = {row["id"]: row for row in rows}
    warnings = []
    global_order_penalties = 0
    for row in rows:
        is_graded = row["id"] in graded_steps
        row_usable = _usable_evidence(row["evidence"], graded=is_graded, min_confidence=effective_min_conf)
        if _merged_duration(row_usable) < MIN_EVIDENCE_SECONDS:
            continue
        for predecessor in row["after"]:
            before = by_id[predecessor]
            before_usable = _usable_evidence(
                before["evidence"],
                graded=(predecessor in graded_steps),
                min_confidence=effective_min_conf,
            )
            if _merged_duration(before_usable) < MIN_EVIDENCE_SECONDS:
                continue
            if (
                row_usable[0].get("decisionTime", row_usable[0]["start"])
                < before_usable[0].get("decisionTime", before_usable[0]["start"])
            ):
                if is_graded:
                    warnings.append(
                        f"顺序异常：{row['name']}早于{before['name']}（已在步骤顺序分中扣减）"
                    )
                else:
                    global_order_penalties += 1
                    warnings.append(
                        f"顺序异常：{row['name']}早于{before['name']}，扣 {ORDER_PENALTY} 分"
                    )
    relevant = {label for row in rows for label in row["acceptedLabels"]}
    accuracy_note = accuracy_note_for_model(protocol["id"], model_info)
    return _with_totals(
        {
            "protocolId": protocol["id"],
            "experimentName": protocol["name"],
            "experimentTier": protocol.get("experimentTier") or experiment_tier_for(protocol["id"]),
            "rubricVersion": protocol["version"],
            "rubricStatus": protocol["rubricStatus"],
            "scoringMode": "automatic",
            "minUsableConfidence": round(effective_min_conf, 3),
            "inferenceSupported": protocol["inferenceSupported"],
            "accuracyNote": accuracy_note,
            "accuracyNoteVersion": 2,
            "modelInfo": model_info,
            "scoringNote": scoring_note,
            "steps": rows,
            "orderWarnings": warnings,
            "orderPenalty": 0 if scoring_note else ORDER_PENALTY * global_order_penalties,
            "unexpectedObservations": [
                copy.deepcopy(row)
                for row in observations
                if row["label"] not in relevant | IGNORED_LABELS
            ],
            "requiresReview": False,
        }
    )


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
        unchanged = score == row["score"] and row["status"] == "auto_scored"
        row["score"] = round(score, 2) if score is not None else None
        row["reviewComment"] = comment
        if not unchanged:
            row["status"] = (
                "reviewed"
                if score is not None
                else "not_scored"
                if row["acceptedLabels"]
                else "not_assessable"
            )
    result["requiresReview"] = False
    return _with_totals(result)
