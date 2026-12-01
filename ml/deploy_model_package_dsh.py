"""第 27 步：把「线上在用的动作模型」打包进项目文件夹（可回退），并准备 GitHub 侧上传目录。

做什么：
1. 把 v3 五成员头（output/universal-semantic-20261031-v3）与 DINO 候选（output/dinov2-20261102/candidate）
   复制到 backend/models/universal-v3-dino058/ 下，只复制模型产物（权重/归一化/配置），不复制 report/log。
2. 逐文件 SHA-256 比对源与副本，并用同一套加载器分别从源/副本装载，比较 mean/std 与全部参数张量是否逐位相同。
3. 写 DEPLOYMENT.json（哈希、输入协议、融合与后处理参数、回退方式、尚未切换的开关）。
4. 在 output/model-replace-dsh-20261103/ 准备 GitHub 侧待上传目录与推送脚本（不执行任何 git 操作）。

不覆盖任何既有模型文件、不删除、不提交 git、不推送。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

SOURCE_V3 = ROOT / "output/universal-semantic-20261031-v3"
SOURCE_DINO = ROOT / "output/dinov2-20261102/candidate"
TARGET = ROOT / "backend/models/universal-v3-dino058"
STAGING = ROOT / "output/model-replace-dsh-20261103"

KEEP_SUFFIX = (".safetensors", ".npz", ".json")
SKIP_NAMES = {"report.json", "run.log", "recheck.json", "step-evaluation.json", "selection.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_package(source: Path, destination: Path) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix not in KEEP_SUFFIX or path.name in SKIP_NAMES:
            continue
        target = destination / path.name
        shutil.copy2(path, target)
        source_hash, target_hash = sha256(path), sha256(target)
        rows.append({"file": path.name, "bytes": path.stat().st_size,
                     "sha256_source": source_hash, "sha256_copy": target_hash,
                     "identical": source_hash == target_hash})
    return rows


def compare_v3(source: Path, copy: Path, device) -> dict:
    import predict_universal_video as served

    left, actions_left = served.load_members(source, device)
    right, actions_right = served.load_members(copy, device)
    checks = {"actions_equal": actions_left == actions_right, "members": len(left) == len(right)}
    max_diff = 0.0
    for (model_a, mean_a, std_a), (model_b, mean_b, std_b) in zip(left, right):
        max_diff = max(max_diff, float(np.abs(mean_a - mean_b).max()), float(np.abs(std_a - std_b).max()))
        for (name_a, tensor_a), (name_b, tensor_b) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
            if name_a != name_b:
                checks["name_mismatch"] = f"{name_a} vs {name_b}"
            max_diff = max(max_diff, float((tensor_a - tensor_b).abs().max()))
    checks["max_abs_param_diff"] = max_diff
    return checks


def compare_dino(source: Path, copy: Path, device) -> dict:
    from calibrate_hand_context_model import load_arm

    checks = {}
    max_diff = 0.0
    for arm in ("dino", "dinohand"):
        left = load_arm(source, arm, device)
        right = load_arm(copy, arm, device)
        checks[f"{arm}_members"] = len(left) == len(right)
        for (model_a, mean_a, std_a), (model_b, mean_b, std_b) in zip(left, right):
            max_diff = max(max_diff, float(np.abs(np.asarray(mean_a) - np.asarray(mean_b)).max()),
                           float(np.abs(np.asarray(std_a) - np.asarray(std_b)).max()))
            for (_, tensor_a), (_, tensor_b) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
                max_diff = max(max_diff, float((tensor_a - tensor_b).abs().max()))
    checks["max_abs_param_diff"] = max_diff
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--staging", type=Path, default=STAGING)
    parser.add_argument("--force", action="store_true", help="覆盖已存在的同名副本（默认拒绝）")
    args = parser.parse_args()
    device = torch.device("cpu")

    v3_target = args.target / "universal-v3"
    dino_target = args.target / "dino-candidate"
    for path in (v3_target, dino_target):
        if path.exists() and any(path.iterdir()) and not args.force:
            raise FileExistsError(f"{path} 已有内容；确认要重打包请加 --force")

    v3_rows = copy_package(SOURCE_V3, v3_target)
    dino_rows = copy_package(SOURCE_DINO, dino_target)
    v3_check = compare_v3(SOURCE_V3, v3_target, device)
    dino_check = compare_dino(SOURCE_DINO, dino_target, device)

    import blend_defaults
    import postprocess_defaults

    model = blend_defaults.load_defaults()
    post = postprocess_defaults.serve()
    payload = {
        "created_by": "ml/deploy_model_package_dsh.py",
        "model_id": "universal-v3-dino058",
        "contents": {
            "universal-v3": {"source": str(SOURCE_V3.relative_to(ROOT)).replace("\\", "/"),
                             "files": v3_rows,
                             "protocol": "5 成员 head，输入 3328 维因果 RGB 特征，输出 26 类；首窗 1.2s、步长 0.5s"},
            "dino-candidate": {"source": str(SOURCE_DINO.relative_to(ROOT)).replace("\\", "/"),
                               "files": dino_rows,
                               "protocol": "dino + dinohand 两臂，各 5 成员，输入 DINOv2/hand 特征"},
        },
        "verification": {"universal_v3": v3_check, "dino_candidate": dino_check,
                         "all_files_identical": all(row["identical"] for row in v3_rows + dino_rows)},
        "blend": {"mode": model.mode, "blend_weight": model.blend_weight,
                  "temperature": model.temperature, "redox_bg_adaptive": model.redox_bg_adaptive},
        "postprocess": {"served_mode": postprocess_defaults.load()["served_name"], **post.as_dict()},
        "wiring": {
            "current_source_of_truth": "ml/predict_universal_video.py 的 MODEL_DIR / DINO_CANDIDATE_DIR "
                                      "仍指向 output/ 下的研究目录；本包是它们的逐字节副本",
            "switch_if_approved": ["MODEL_DIR = ROOT/'backend/models/universal-v3-dino058/universal-v3'",
                                   "DINO_CANDIDATE_DIR = ROOT/'backend/models/universal-v3-dino058/dino-candidate'"],
            "note": "切换这两行会改动 codex 正在维护的文件，需要他或用户同意后由一次提交完成；本步只打包不切换。",
        },
        "rollback": {
            "no_change_needed": "本包只是新增目录，未覆盖任何既有模型文件，回退=删除该目录（或保留不用）",
            "action_model_rollback": "python -m ml.blend_defaults --mode v3（把 v3_dino_blend 切回纯 v3）",
            "postprocess_rollback": "python -m ml.postprocess_defaults --write --legacy-as-default",
        },
    }
    args.target.mkdir(parents=True, exist_ok=True)
    (args.target / "DEPLOYMENT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # GitHub 侧待上传目录（只复制，不执行 git）
    repo_models = args.staging / "repo-staging/models/universal-v3-dino058"
    for source_dir, name in ((v3_target, "universal-v3"), (dino_target, "dino-candidate")):
        destination = repo_models / name
        destination.mkdir(parents=True, exist_ok=True)
        for item in sorted(source_dir.iterdir()):
            shutil.copy2(item, destination / item.name)
    shutil.copy2(args.target / "DEPLOYMENT.json", repo_models / "DEPLOYMENT.json")
    (args.staging / "README.md").write_text(
        "# GitHub 侧待上传内容（未提交、未推送）\n\n"
        "本次只准备目录，未执行任何 git 命令。步骤如下（需要用户授权后由有凭据的人执行）：\n\n"
        "1. **不要在现有克隆里提交**：`output/lab-scoring-system-20261103-antigravity/repo` 的索引处于"
        "「205 个文件已 staged 删除、同批文件又以 untracked 存在」的异常状态，直接提交会把仓库文件删掉。\n"
        "2. 建议做法：新克隆一份 → `git checkout -b model/universal-v3-dino058` → 把本目录 "
        "`repo-staging/models/universal-v3-dino058/` 复制进仓库 `models/` → `git add` 只加这一个目录 → "
        "`git commit -m \"add universal v3+DINO 0.58 action model package (B-grade evidence)\"` → "
        "`git push -u origin model/universal-v3-dino058`。\n"
        "3. 或者由用户决定直接推到 main（不建议，仓库原 main 的评分逻辑与本模型输入协议不同，"
        "需要同时改 backend_api.py 的接入层，属于代码改动，超出本步范围）。\n",
        encoding="utf-8")
    print(json.dumps({"target": str(args.target), "staging": str(args.staging),
                      "v3_files": len(v3_rows), "dino_files": len(dino_rows),
                      "all_files_identical": payload["verification"]["all_files_identical"],
                      "v3_param_diff": v3_check["max_abs_param_diff"],
                      "dino_param_diff": dino_check["max_abs_param_diff"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
