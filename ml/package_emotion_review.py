"""Create a local manual-review pack; never relabel or train automatically."""
from __future__ import annotations

import json
import sys

import train_emotion_weak as weak

DEST = weak.ROOT / "output/emotion-review-pack-20261102-codex"


def verify_queue(queue, training):
    if queue.get("labels_changed") is not False:
        raise ValueError("Review queue must retain original labels")
    by_id = {r["id"]: r for r in training}
    seen = set()
    result = []
    for row in queue["rows"]:
        original = by_id.get(row["id"])
        if original is None or row["id"] in seen or row["role"] != "train":
            raise ValueError("Only unique known training rows may be packaged")
        if original["hash"] != row["hash"] or weak.CLASSES[original["truth"]] != row["existing_label"]:
            raise ValueError("Queue source or existing label changed")
        seen.add(row["id"])
        result.append(original)
    return result


def review_html(rows):
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    return r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>情绪训练难例人工复核</title>
<style>body{font:16px system-ui;background:#f3f5f8;color:#142338;margin:24px}header{position:sticky;top:0;background:#f3f5f8;padding:12px 0}h1{font-size:24px}button,select{font:inherit;padding:8px;border:1px solid #8291a5;border-radius:6px}button{background:#173f74;color:white;cursor:pointer}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:16px}.card{background:white;border:1px solid #d8dee8;padding:14px;border-radius:12px}.card img{width:100%;height:190px;object-fit:contain;background:#e7ebf0}.card p{overflow-wrap:anywhere;font-size:14px}.card select{width:100%}#status{margin-left:16px}</style>
<header><h1>训练难例人工复核</h1><p>原标签与模型猜测均待核对；不确定或图像无效可单独标记。保存结果不会自动修改训练标签。</p><button id="export">下载复核 JSON</button><span id="status" role="status"></span></header><main id="grid"></main>
<script>
const rows=__DATA__;
const classes=['unreviewed','anger','disgust','fear','happiness','neutral','sadness','surprise','uncertain','invalid'];
const names=['未复核','愤怒','厌恶','恐惧','开心','中性','悲伤','惊讶','无法确定','图片无效'];
const storageKey='emotion-manual-review-20261102';let saved={};
try{saved=JSON.parse(localStorage.getItem(storageKey)||'{}')}catch(e){document.getElementById('status').textContent='本地保存不可用，请及时下载 JSON';}
function status(){document.getElementById('status').textContent=rows.filter(r=>saved[r.id]&&saved[r.id]!=='unreviewed').length+' / '+rows.length+' 已复核';}
for(const row of rows){const card=document.createElement('section');card.className='card';const img=document.createElement('img');img.src=row.image;img.alt='待人工复核的人脸 '+row.id;img.loading='lazy';card.append(img);const p=document.createElement('p');p.textContent=row.id+' | 原标签：'+row.existing_label+' | 模型：'+row.model_prediction+' | '+row.kind;card.append(p);const select=document.createElement('select');select.setAttribute('aria-label','人工标签 '+row.id);classes.forEach((c,i)=>{const option=document.createElement('option');option.value=c;option.textContent=names[i];select.append(option)});select.value=classes.includes(saved[row.id])?saved[row.id]:'unreviewed';select.onchange=()=>{saved[row.id]=select.value;try{localStorage.setItem(storageKey,JSON.stringify(saved))}catch(e){document.getElementById('status').textContent='保存失败，请下载 JSON';return}status()};card.append(select);document.getElementById('grid').append(card)}status();
document.getElementById('export').onclick=()=>{const output={schemaVersion:1,source:'training-hard-review-queue',automatic_relabeling:false,rows:rows.map(row=>({...row,reviewed_label:saved[row.id]&&saved[row.id]!=='unreviewed'?saved[row.id]:null}))};const url=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download='emotion-manual-review.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
</script></html>'''.replace("__DATA__", payload)


def run():
    import cv2
    import numpy as np
    queue_path = weak.DEST / "training-hard-review-queue.json"
    queue = weak.read_json(queue_path)
    training = weak.read_json(weak.OLD / "external-arm-manifest.json")["rows"]
    rows = verify_queue(queue, training)
    # This loader materializes only requested train/validation FER pixels.
    sys.path.insert(0, str(weak.OLD.parent / "partial"))
    import partial_train
    store = partial_train.safe_store(rows)
    DEST.mkdir(exist_ok=False)
    (DEST / "faces").mkdir()
    packaged = []
    for i, (entry, original) in enumerate(zip(queue["rows"], rows, strict=True)):
        image = store.image(original)
        if image is None or image.size == 0:
            raise ValueError("Missing review image")
        # Lossless PNG preserves the original decoded crop for human review.
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Cannot encode review image")
        path = DEST / "faces" / f"{i:04d}.png"
        with path.open("xb") as stream:
            stream.write(encoded.tobytes())
        decoded = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if not np.array_equal(image, decoded):
            raise ValueError("Review crop lossless roundtrip mismatch")
        packaged.append({**entry, "image": f"faces/{i:04d}.png", "reviewed_label": None})
    with (DEST / "index.html").open("x", encoding="utf-8") as stream:
        stream.write(review_html(packaged))
    weak.save_once(DEST / "manifest.json", {"n": len(packaged), "queue_sha256": weak.sha256(queue_path), "role": "train", "labels_changed": False,
                   "lossless_roundtrips_passed": len(packaged), "rows": packaged})
    weak.save_once(DEST / "SHA256SUMS.json", {str(p.relative_to(DEST)): weak.sha256(p) for p in DEST.rglob("*") if p.is_file()})
    print(json.dumps({"n": len(packaged), "review_page": str(DEST / "index.html"), "labels_changed": False}))


if __name__ == "__main__":
    run()
