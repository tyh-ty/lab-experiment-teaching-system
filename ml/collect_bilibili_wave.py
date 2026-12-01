"""Reusable Bilibili real-lab video collector with buvid3 cookie, strict title filters & 5s contact sheets."""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
    "Accept-Language": "zh-CN,zh;q=0.9",
}
GLOBAL_REJECT_PATTERNS = (
    "101", "nobook", "仿真", "虚拟", "动画", "ppt", "课件", "刷题", "习题", "真题",
    "讲解", "一轮复习", "二轮复习", "高考真题", "模拟题", "压轴", "秒杀", "大招",
    "微课", "乐乐课堂", "洋葱", "高途", "猿辅导", "作业帮", "黄夫人", "坤哥",
    "一题", "例题", "解题", "考法", "易错", "结论", "模型", "推导",
)


def make_opener() -> urllib.request.OpenerDirector:
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = list(HEADERS.items())
    try:
        opener.open("https://www.bilibili.com/", timeout=10).read(1024)
    except Exception:
        pass
    return opener


def load_existing_blocklist() -> tuple[set[str], set[str]]:
    bvids: set[str] = set()
    uploaders: set[str] = set()
    for path in (ROOT / "ml/annotations").glob("*.json"):
        try:
            text = path.read_text(encoding="utf-8")
            bvids.update(re.findall(r"BV[0-9A-Za-z]{10}", text))
        except Exception:
            pass
    for manifest in (ROOT / "datasets").rglob("manifest.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for v in data.get("videos", []):
                if isinstance(v, dict):
                    if v.get("bvid"):
                        bvids.add(str(v["bvid"]))
                    if v.get("uploader"):
                        uploaders.add(str(v["uploader"]).strip())
                    if v.get("uploader_id"):
                        uploaders.add(str(v["uploader_id"]).strip())
        except Exception:
            pass
    return bvids, uploaders


def _parse_duration(dur_str: str) -> float:
    parts = [int(p) for p in str(dur_str).split(":") if p.isdigit()]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return 0.0


def search_bilibili(opener: urllib.request.OpenerDirector, query: str, page: int = 1) -> list[dict[str, Any]]:
    url = (
        "https://api.bilibili.com/x/web-interface/search/type?"
        + urllib.parse.urlencode({"search_type": "video", "keyword": query, "page": page, "page_size": 30})
    )
    with opener.open(url, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    results = payload.get("data", {}).get("result") or []
    out = []
    for item in results:
        bvid = str(item.get("bvid") or "").strip()
        if not bvid:
            continue
        title = re.sub(r"<[^>]+>", "", str(item.get("title") or "")).strip()
        author = str(item.get("author") or "").strip()
        mid = str(item.get("mid") or "").strip()
        dur_s = _parse_duration(str(item.get("duration") or "0:00"))
        out.append({
            "bvid": bvid,
            "url": f"https://www.bilibili.com/video/{bvid}",
            "title": title,
            "uploader": author,
            "uploader_id": mid,
            "duration_s": dur_s,
            "play": int(item.get("play") or 0),
        })
    return out


def download_video_only(item: dict[str, Any], raw_dir: Path) -> Path | None:
    bvid = item["bvid"]
    out_mp4 = raw_dir / f"{bvid}.mp4"
    if out_mp4.is_file() and out_mp4.stat().st_size > 200_000:
        return out_mp4
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--no-playlist",
        "--retries", "2",
        "-f", "bv*[height<=480][ext=mp4]/b[height<=480][ext=mp4]/bv*[height<=720][ext=mp4]/best[ext=mp4]",
        "-o", str(out_mp4),
        item["url"],
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 200_000:
        return out_mp4
    return None


def make_contact_sheet(video_path: Path, out_jpg: Path, step_s: float = 5.0, cols: int = 5) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    dur = total_frames / fps if fps > 0 else 0.0
    tiles = []
    t = 2.0
    while t < max(dur - 0.5, 3.0) and len(tiles) < 60:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        mm, ss = int(t // 60), int(t % 60)
        cv2.rectangle(thumb, (4, 4), (78, 28), (0, 0, 0), -1)
        cv2.putText(thumb, f"{mm:02d}:{ss:02d}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(thumb)
        t += step_s
    cap.release()
    if not tiles:
        raise ValueError(f"No frames decoded from {video_path}")
    rows = (len(tiles) + cols - 1) // cols
    grid = np.zeros((rows * 180, cols * 320, 3), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        grid[r * 180:(r + 1) * 180, c * 320:(c + 1) * 320] = tile
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return round(dur, 1)


def title_matches(title: str, must_any_groups: list[tuple[str, ...]], extra_reject: tuple[str, ...]) -> bool:
    tl = title.lower()
    if any(bad in tl for bad in GLOBAL_REJECT_PATTERNS) or any(bad in tl for bad in extra_reject):
        return False
    return all(any(kw in tl for kw in grp) for grp in must_any_groups)


def collect_experiment(
    opener: urllib.request.OpenerDirector,
    exp_id: str,
    queries: list[str],
    must_any_groups: list[tuple[str, ...]],
    extra_reject: tuple[str, ...],
    target_count: int,
    out_root: Path,
    block_bvids: set[str],
    block_uploaders: set[str],
) -> dict[str, Any]:
    raw_dir = out_root / exp_id / "raw"
    sheets_dir = out_root / exp_id / "contact_sheets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    seen_bvid = set(block_bvids)
    seen_up = set(block_uploaders)

    for q in queries:
        for page in (1, 2, 3, 4, 5):
            try:
                items = search_bilibili(opener, q, page=page)
            except Exception as exc:
                print(f"[{exp_id}] search err q={q!r} p={page}: {exc}", flush=True)
                time.sleep(1.5)
                continue
            for it in items:
                bvid = it["bvid"]
                up = it["uploader"]
                uid = it["uploader_id"]
                if bvid in seen_bvid or up in seen_up or uid in seen_up:
                    continue
                if not (65.0 <= it["duration_s"] <= 360.0):
                    continue
                if not title_matches(it["title"], must_any_groups, extra_reject):
                    continue
                seen_bvid.add(bvid)
                seen_up.add(up)
                seen_up.add(uid)
                candidates.append(it)
            time.sleep(0.9)
            if len(candidates) >= target_count + 6:
                break
        if len(candidates) >= target_count + 6:
            break

    print(f"[{exp_id}] found {len(candidates)} HIGH-PURITY unique-uploader candidates; downloading up to {target_count}...", flush=True)
    downloaded: list[dict[str, Any]] = []

    def _job(it: dict[str, Any]) -> dict[str, Any] | None:
        mp4 = download_video_only(it, raw_dir)
        if mp4 is None:
            return None
        jpg = sheets_dir / f"{it['bvid']}.jpg"
        dur = make_contact_sheet(mp4, jpg)
        rec = dict(it)
        rec["experiment"] = exp_id
        rec["duration_s"] = dur
        rec["local_path"] = str(mp4)
        rec["contact_sheet_path"] = str(jpg)
        rec["status"] = "PENDING_AUDIT"
        return rec

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_job, it) for it in candidates[: target_count + 4]]
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"[{exp_id}] err: {exc}", flush=True)
                continue
            if rec is not None:
                downloaded.append(rec)
                print(f"[{exp_id}] ({len(downloaded)}/{target_count}) {rec['bvid']} {rec['duration_s']}s | {rec['uploader']} | {rec['title'][:45]}", flush=True)
                if len(downloaded) >= target_count:
                    break

    manifest = {
        "experiment": exp_id,
        "target_count": target_count,
        "downloaded_count": len(downloaded),
        "videos": downloaded,
    }
    (out_root / exp_id / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", choices=("wave1", "wave2", "wave3", "wave4", "wave5", "wave6", "wave7", "confirm_v2"), default="wave1")
    parser.add_argument("--experiments", type=str, default="", help="Comma-separated subset of experiments")
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()

    default_roots = {
        "wave1": ROOT / "datasets/wave1-physics-force-batch2-20261127",
        "wave2": ROOT / "datasets/wave2-wetlab-20261127",
        "wave3": ROOT / "datasets/wave3-expand-20261127",
        "wave4": ROOT / "datasets/wave4-wetlab-boost-20261129",
        "wave5": ROOT / "datasets/wave5-force-microscope-20261130",
        "wave6": ROOT / "datasets/wave6-optics-20261130",
        "wave7": ROOT / "datasets/wave7-chembio-20261130",
        "confirm_v2": ROOT / "datasets/confirm-v2-fresh-20261128",
    }
    out_root = args.out_root or default_roots[args.wave]
    opener = make_opener()
    block_bvids, block_uploaders = load_existing_blocklist()
    print(f"[Blocklist] {len(block_bvids)} existing BVIDs, {len(block_uploaders)} uploaders", flush=True)

    wave1_specs = {
        "parallelogram": {
            "queries": [
                "验证力的平行四边形定则 实验",
                "探究两个互成角度的力的合成规律",
                "力的平行四边形定则 实拍",
                "探究求合力的方法 实验",
            ],
            "must_any": [
                ("平行四边形", "力的合成", "求合力"),
                ("实验", "定则", "探究", "验证", "合力"),
            ],
            "reject": ("面积", "数学", "几何", "判定", "性质", "四年级", "五年级", "八年级", "向量"),
        },
        "hooke_spring": {
            "queries": [
                "探究弹簧弹力与形变量的关系 实验",
                "探究弹力和弹簧伸长的关系",
                "探究弹簧弹力与伸长量的关系",
                "胡克定律 实验 钩码",
            ],
            "must_any": [
                ("弹簧", "胡克"),
                ("弹力", "伸长", "形变", "胡克"),
                ("实验", "探究", "关系", "测量", "定律"),
            ],
            "reject": ("水弹", "玩具", "小车", "橡皮筋", "发射", "改造", "机械", "制图"),
        },
    }
    wave2_specs = {
        "dna": {
            "queries": [
                "DNA的粗提取与鉴定 实验",
                "洋葱 DNA 提取 实验 实拍",
                "草莓 香蕉 DNA提取 实验",
                "高中生物 DNA粗提取 实验操作",
            ],
            "must_any": [
                ("dna", "DNA"),
                ("提取", "粗提取", "鉴定"),
                ("实验", "操作", "洋葱", "草莓", "香蕉", "鸡血"),
            ],
            "reject": ("基因检测", "亲子鉴定", "纪录片", "科普", "进化", "音乐", "舞蹈", "游戏"),
        },
        "thermodynamics": {
            "queries": [
                "比较不同物质吸热的情况 实验",
                "测量物质的比热容 实验",
                "比热容 实验 实拍 水 油",
                "量热器 测比热容 实验",
            ],
            "must_any": [
                ("比热容", "吸热", "量热"),
                ("实验", "测量", "探究", "比较"),
            ],
            "reject": ("制冷", "空调", "发动机", "地暖", "热水器"),
        },
        "precipitation": {
            "queries": [
                "粗盐提纯 过滤 实验",
                "沉淀 过滤 实验 化学 操作",
                "硫酸钡 氯化银 沉淀 实验",
                "初中化学 过滤 实验操作 实拍",
            ],
            "must_any": [
                ("沉淀", "过滤", "粗盐"),
                ("实验", "操作", "化学", "反应", "提纯"),
            ],
            "reject": ("鱼缸", "净水", "咖啡", "污水处理", "滤芯", "机油"),
        },
        "titration": {
            "queries": [
                "酸碱中和滴定 实验操作 实拍",
                "强酸强碱 中和滴定 实验",
                "滴定管 酸碱滴定 实验 演示",
            ],
            "must_any": [
                ("滴定",),
                ("酸碱", "中和", "滴定管", "实验", "操作"),
            ],
            "reject": ("滴定法", "考点", "图像", "曲线", "计算"),
        },
        "enzyme": {
            "queries": [
                "探究温度对酶活性的影响 实验",
                "温度对淀粉酶活性的影响 实验",
                "高中生物 酶活性 温度 实验操作",
            ],
            "must_any": [
                ("酶",),
                ("温度", "活性", "淀粉酶", "过氧化氢酶"),
                ("实验", "探究", "影响", "操作"),
            ],
            "reject": ("护肤", "洗衣液", "消化", "保健"),
        },
        "redox": {
            "queries": [
                "氧化还原反应 实验 实拍",
                "高锰酸钾 亚硫酸钠 氧化还原 实验",
                "铁离子 亚铁离子 氧化还原 实验",
            ],
            "must_any": [
                ("氧化", "还原", "高锰酸钾", "铁离子"),
                ("实验", "反应", "现象", "演示"),
            ],
            "reject": ("配平", "化合价", "口诀", "方程式", "技巧"),
        },
    }
    wave3_specs = {
        "hooke_spring": {
            "queries": [
                "探究弹簧弹力与伸长量的关系 实拍",
                "胡克定律 实验 钩码 弹簧",
                "探究弹簧的弹力与形变量的关系 实验操作",
                "弹簧测力计 钩码 伸长量 实验",
            ],
            "must_any": [
                ("弹簧", "胡克"),
                ("弹力", "伸长", "形变", "钩码", "胡克"),
                ("实验", "探究", "关系", "测量", "定律", "实拍"),
            ],
            "reject": ("水弹", "玩具", "小车", "橡皮筋", "发射", "改造", "机械", "制图"),
            "count": 14,
        },
        "organic": {
            "queries": [
                "乙酸乙酯的制备 实验 实拍",
                "实验室制取乙酸乙酯 操作",
                "高中化学 乙酸乙酯 制备 实验",
            ],
            "must_any": [
                ("乙酸乙酯",),
                ("制备", "制取", "合成", "实验", "操作"),
            ],
            "reject": ("工业", "工厂", "香气", "调香", "方程式", "考点"),
            "count": 10,
        },
        "microscope": {
            "queries": [
                "光学显微镜的使用 实验操作 实拍",
                "练习使用显微镜 制作临时装片 实验",
                "初中生物 显微镜 对光 观察 实验",
            ],
            "must_any": [
                ("显微镜",),
                ("使用", "操作", "对光", "装片", "观察", "实验"),
            ],
            "reject": ("电子显微镜", "开箱", "测评", "手机", "修理", "镜头", "维修", "购买"),
            "count": 8,
        },
        "optics": {
            "queries": [
                "测量玻璃的折射率 插针法 实验",
                "插针法测玻璃砖折射率 实拍",
                "高中物理 测定玻璃的折射率 实验",
            ],
            "must_any": [
                ("折射率", "玻璃砖", "插针"),
                ("实验", "测量", "测定", "探究"),
            ],
            "reject": ("全反射", "棱镜", "眼镜", "近视", "镜头"),
            "count": 6,
        },
        "cell": {
            "queries": [
                "植物细胞的质壁分离及复原 实验",
                "质壁分离和复原 紫色洋葱 实验操作",
                "高中生物 质壁分离 实验 实拍",
            ],
            "must_any": [
                ("质壁分离",),
                ("实验", "复原", "洋葱", "观察", "操作"),
            ],
            "reject": ("考点", "选择题", "高考"),
            "count": 6,
        },
    }
    confirm_v2_specs = {
        "parallelogram": {
            "queries": [
                "验证力的平行四边形定则 实验操作 实拍",
                "力的合成规律 弹簧测力计 橡皮条 实验",
                "高中物理 互成角度的力的合成 实验",
            ],
            "must_any": [("平行四边形", "力的合成", "求合力"), ("实验", "定则", "探究", "验证", "合力")],
            "reject": ("面积", "数学", "几何", "判定", "性质", "四年级", "五年级", "八年级", "向量"),
            "count": 5,
        },
        "hooke_spring": {
            "queries": [
                "探究弹簧弹力与形变量的关系 实拍",
                "胡克定律 弹簧 钩码 测量 实验",
                "高中物理 探究弹力和弹簧伸长的关系 实验操作",
            ],
            "must_any": [("弹簧", "胡克"), ("弹力", "伸长", "形变", "钩码", "胡克"), ("实验", "探究", "关系", "测量", "定律")],
            "reject": ("水弹", "玩具", "小车", "橡皮筋", "发射", "改造", "机械", "制图"),
            "count": 5,
        },
        "dna": {
            "queries": [
                "DNA粗提取与鉴定 实验操作 实拍",
                "草莓 洋葱 DNA提取 实验课",
            ],
            "must_any": [("dna", "DNA"), ("提取", "粗提取", "鉴定"), ("实验", "操作", "洋葱", "草莓", "香蕉", "鸡血")],
            "reject": ("基因检测", "亲子鉴定", "纪录片", "科普", "进化", "音乐", "舞蹈", "游戏"),
            "count": 5,
        },
        "thermodynamics": {
            "queries": [
                "比较不同物质吸热能力 实验操作 实拍",
                "初中物理 探究水与煤油吸热 比热容 实验",
            ],
            "must_any": [("比热容", "吸热", "量热"), ("实验", "测量", "探究", "比较")],
            "reject": ("制冷", "空调", "发动机", "地暖", "热水器"),
            "count": 5,
        },
        "titration": {
            "queries": [
                "酸碱中和滴定 滴定管 实验 实拍",
                "大学分析化学 酸碱滴定 实验操作",
            ],
            "must_any": [("滴定",), ("酸碱", "中和", "滴定管", "实验", "操作")],
            "reject": ("滴定法", "考点", "图像", "曲线", "计算"),
            "count": 5,
        },
        "microscope": {
            "queries": [
                "显微镜的使用 对光 调焦 实验 实拍",
                "生物实验 练习使用光学显微镜 操作",
            ],
            "must_any": [("显微镜",), ("使用", "操作", "对光", "装片", "观察", "实验")],
            "reject": ("电子显微镜", "开箱", "测评", "手机", "修理", "镜头", "维修", "购买"),
            "count": 5,
        },
    }
    wave4_specs = {
        "thermodynamics": {
            "queries": [
                "比较不同物质吸热的情况 实验 实拍",
                "探究不同物质的吸热能力 实验",
                "测量物质的比热容 实验操作",
                "比热容 实验 水 食用油 煤油",
                "初中物理 比热容 实验 演示",
                "九年级物理 比较不同物质的吸热能力",
                "电加热器 水 食用油 吸热 实验",
                "混合法测金属比热容 量热器 实验",
                "大学物理 比热容 测定 实验",
                "探究水和煤油的吸热能力 实验",
            ],
            "must_any": [
                ("比热容", "吸热", "量热"),
                ("实验", "测量", "探究", "比较", "测定", "演示", "操作"),
            ],
            "reject": ("制冷", "空调", "发动机", "地暖", "热水器", "海陆风"),
            "count": 22,
        },
        "titration": {
            "queries": [
                "酸碱中和滴定 实验操作 实拍",
                "强酸强碱 中和滴定 实验",
                "滴定管 酸碱滴定 实验 演示",
                "高中化学 酸碱中和滴定 实验",
                "分析化学 酸碱滴定 实验操作",
                "氢氧化钠 盐酸 滴定 实验",
                "酸式滴定管 碱式滴定管 滴定 实验",
                "酚酞 甲基橙 酸碱滴定 终点 实验",
                "大学化学 酸碱滴定 标定 实验",
                "食醋总酸量测定 滴定 实验",
            ],
            "must_any": [
                ("滴定",),
                ("酸碱", "中和", "滴定管", "实验", "操作", "标定", "总酸"),
            ],
            "reject": ("滴定法", "考点", "图像", "曲线", "计算", "误差分析"),
            "count": 22,
        },
        "dna": {
            "queries": [
                "DNA的粗提取与鉴定 实验",
                "洋葱 DNA 提取 实验 实拍",
                "草莓 香蕉 DNA提取 实验",
                "高中生物 DNA粗提取 实验操作",
                "菜花 猕猴桃 DNA粗提取 实验",
                "鸡血 猪肝 DNA 提取 实验",
                "生物实验 提取DNA 实拍 操作",
                "DNA粗提取与鉴定 二苯胺 沸水浴",
                "家庭实验 提取草莓DNA 香蕉DNA",
                "高中生物选修 DNA提取 实验室",
            ],
            "must_any": [
                ("dna", "DNA"),
                ("提取", "粗提取", "鉴定"),
                ("实验", "操作", "洋葱", "草莓", "香蕉", "鸡血", "菜花", "猕猴桃", "猪肝", "二苯胺"),
            ],
            "reject": ("基因检测", "亲子鉴定", "纪录片", "科普", "进化", "音乐", "舞蹈", "游戏", "试剂盒", "离心柱", "质粒"),
            "count": 22,
        },
    }
    wave5_specs = {
        "parallelogram": {
            "queries": [
                "验证力的平行四边形定则 实验 实拍",
                "探究两个互成角度的力的合成规律 实验",
                "高中物理 力的平行四边形定则 实验操作",
                "探究求合力的方法 实验 实拍",
                "平行四边形定则 弹簧测力计 橡皮条 实验",
                "互成角度的力的合成 实验演示",
                "物理实验 力的合成 弹簧秤 橡皮筋",
                "验证平行四边形定则 实验室 操作",
                "高中物理必修一 力的合成 实验",
                "两个互成角度的力的合成规律 演示实验",
            ],
            "must_any": [
                ("平行四边形", "力的合成", "求合力"),
                ("实验", "定则", "探究", "验证", "合力", "演示", "操作"),
            ],
            "reject": ("面积", "数学", "几何", "判定", "性质", "四年级", "五年级", "八年级", "向量"),
            "count": 22,
        },
        "hooke_spring": {
            "queries": [
                "探究弹簧弹力与形变量的关系 实验",
                "探究弹力和弹簧伸长的关系 实拍",
                "探究弹簧弹力与伸长量的关系 实验操作",
                "胡克定律 实验 钩码 弹簧",
                "高中物理 探究弹簧弹力与形变量的关系",
                "弹簧测力计 钩码 伸长量 实验演示",
                "物理实验 胡克定律 挂钩码 刻度尺",
                "探究弹簧伸长量与拉力关系 实验",
                "高中物理必修一 胡克定律 实验",
                "测弹簧劲度系数 实验操作 实拍",
            ],
            "must_any": [
                ("弹簧", "胡克"),
                ("弹力", "伸长", "形变", "钩码", "胡克", "劲度系数"),
                ("实验", "探究", "关系", "测量", "定律", "演示", "操作", "实拍"),
            ],
            "reject": ("水弹", "玩具", "小车", "橡皮筋", "发射", "改造", "机械", "制图"),
            "count": 22,
        },
        "microscope": {
            "queries": [
                "光学显微镜的使用 实验操作 实拍",
                "练习使用显微镜 实验 演示",
                "初中生物 显微镜 对光 调焦 观察 实验",
                "七年级生物 练习使用显微镜 实验操作",
                "高中生物 高倍显微镜的使用 实验",
                "显微镜 制作临时装片 观察洋葱表皮 实验",
                "生物实验课 显微镜使用方法 实拍",
                "双目显微镜 光学显微镜 使用操作 教学",
                "中学实验 显微镜对光 粗准焦螺旋 细准焦螺旋",
                "使用显微镜观察细胞 实验操作 实拍",
            ],
            "must_any": [
                ("显微镜",),
                ("使用", "操作", "对光", "装片", "观察", "实验", "调焦", "演示"),
            ],
            "reject": ("电子显微镜", "开箱", "测评", "手机", "修理", "镜头", "维修", "购买", "推荐", "选购"),
            "count": 22,
        },
    }
    wave6_specs = {
        "optics": {
            "queries": [
                "插针法测定玻璃的折射率 实验 实拍",
                "测量玻璃的折射率 插针法 实验操作",
                "高中物理 测量玻璃的折射率 实拍",
                "玻璃砖 折射率 大头针 实验演示",
                "测定玻璃的折射率 实验 操作",
                "光学实验 玻璃砖 折射率 插针",
                "高中物理选修 测玻璃折射率 实验",
                "平行玻璃砖 测定折射率 实验课",
            ],
            "must_any": [
                ("折射率", "玻璃砖", "插针"),
                ("实验", "测量", "测定", "探究", "操作", "演示", "实拍"),
            ],
            "reject": ("全反射", "棱镜", "眼镜", "近视", "镜头", "相机", "单反"),
            "count": 22,
        },
    }
    wave7_specs = {
        "redox": {
            "queries": [
                "氧化还原反应 实验 实拍",
                "高锰酸钾 亚硫酸钠 氧化还原 实验",
                "铁离子 亚铁离子 氧化还原 实验操作",
                "氯化铁 碘化钾 氧化还原 实验",
                "氯水 溴化钠 碘化钾 置换 氧化还原 实验",
                "高中化学 氧化还原反应 演示实验",
                "Fe2+ Fe3+ 相互转化 实验 实拍",
                "硫酸亚铁 过氧化氢 高锰酸钾 实验",
            ],
            "must_any": [
                ("氧化", "还原", "高锰酸钾", "铁离子", "亚铁", "氯水", "溴", "碘化钾"),
                ("实验", "反应", "现象", "演示", "操作", "转化"),
            ],
            "reject": ("配平", "化合价", "口诀", "方程式", "技巧", "规律", "守恒"),
            "count": 22,
        },
        "organic": {
            "queries": [
                "乙酸乙酯的制备 实验 实拍",
                "实验室制取乙酸乙酯 操作",
                "高中化学 乙酸乙酯 制备 实验",
                "乙醇 乙酸 浓硫酸 乙酸乙酯 实验",
                "酯化反应 乙酸乙酯 演示实验",
                "有机化学 乙酸乙酯的制备与提纯 实验",
                "制取乙酸乙酯 饱和碳酸钠 实验",
            ],
            "must_any": [
                ("乙酸乙酯", "酯化反应"),
                ("制备", "制取", "合成", "实验", "操作", "演示"),
            ],
            "reject": ("工业", "工厂", "香气", "调香", "方程式", "考点"),
            "count": 22,
        },
        "precipitation": {
            "queries": [
                "粗盐提纯 过滤 实验 实拍",
                "沉淀 过滤 实验 化学 操作",
                "初中化学 过滤 实验操作 演示",
                "硫酸钡 氯化银 沉淀反应 实验",
                "化学实验 过滤 一贴二低三靠 实拍",
                "硫酸铜 氢氧化钠 沉淀 过滤 实验",
                "粗盐中难溶性杂质的去除 过滤 实验",
            ],
            "must_any": [
                ("沉淀", "过滤", "粗盐"),
                ("实验", "操作", "化学", "反应", "提纯", "去除", "演示"),
            ],
            "reject": ("鱼缸", "净水", "咖啡", "污水处理", "滤芯", "机油", "空气"),
            "count": 22,
        },
        "enzyme": {
            "queries": [
                "探究温度对酶活性的影响 实验 实拍",
                "温度对淀粉酶活性的影响 实验操作",
                "高中生物 酶活性 温度 实验 演示",
                "淀粉酶 淀粉 碘液 温度 实验",
                "探究温度对酶的活性影响 实验室",
                "过氧化氢酶 温度 活性 实验操作",
                "生物实验 影响酶活性的条件 温度",
            ],
            "must_any": [
                ("酶",),
                ("温度", "活性", "淀粉酶", "过氧化氢酶"),
                ("实验", "探究", "影响", "操作", "演示"),
            ],
            "reject": ("护肤", "洗衣液", "消化", "保健", "洗发水"),
            "count": 22,
        },
        "cell": {
            "queries": [
                "植物细胞的质壁分离及复原 实验 实拍",
                "质壁分离和复原 紫色洋葱 实验操作",
                "高中生物 质壁分离 实验 演示",
                "观察植物细胞的质壁分离与复原 实验",
                "洋葱鳞片叶 质壁分离 显微镜 实验",
                "生物实验 质壁分离 蔗糖溶液 清水",
                "质壁分离及复原 显微观察 实拍",
            ],
            "must_any": [
                ("质壁分离",),
                ("实验", "复原", "洋葱", "观察", "操作", "演示", "显微镜"),
            ],
            "reject": ("考点", "选择题", "高考", "曲线", "专题"),
            "count": 22,
        },
    }
    specs = {
        "wave1": wave1_specs,
        "wave2": wave2_specs,
        "wave3": wave3_specs,
        "wave4": wave4_specs,
        "wave5": wave5_specs,
        "wave6": wave6_specs,
        "wave7": wave7_specs,
        "confirm_v2": confirm_v2_specs,
    }[args.wave]
    if args.experiments.strip():
        wanted = {x.strip() for x in args.experiments.split(",") if x.strip()}
        specs = {k: v for k, v in specs.items() if k in wanted}
    for exp_id, cfg in specs.items():
        target_n = int(cfg.get("count", args.count)) if args.wave in ("wave3", "wave4", "wave5", "wave6", "wave7", "confirm_v2") else args.count
        collect_experiment(
            opener,
            exp_id,
            cfg["queries"],
            cfg["must_any"],
            cfg["reject"],
            target_n,
            out_root,
            block_bvids,
            block_uploaders,
        )


if __name__ == "__main__":
    main()
