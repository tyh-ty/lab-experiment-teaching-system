"""Apply visually reviewed AI label corrections to NEW annotation copies only.

Existing training/evaluation windows must use overlay_window_labels: reloading
split segments would change their 1.1s warm-up and stride, confounding comparison.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def overlay_window_labels(video, patches, actions):
    """Keep original video/time/window identities; alter labels inside reviewed spans."""
    labels = video['labels'].copy()
    for patch in patches:
        if patch['video'] != video['id']:
            continue
        picked = (video['times'] >= patch['start']) & (video['times'] < patch['end'])
        old = actions.index(patch['old']); new = actions.index(patch['new'])
        if (labels[picked] != old).any():
            raise ValueError('Patch conflicts with original window labels')
        labels[picked] = new
    return labels


def replace_interval(segments, patch):
    """Replace an entirely covered old-label interval, preserving its complement."""
    start,end=patch['start'],patch['end'];result=[];covered=0.
    if not 0 <= start < end:
        raise ValueError('Invalid patch interval')
    previous_end=-float('inf')
    for a,b,_label in segments:
        if not np.isfinite(a) or not np.isfinite(b) or a>=b or a<previous_end:
            raise ValueError('Original intervals must be sorted and non-overlapping')
        previous_end=b
    for a,b,label in segments:
        lo=max(a,start);hi=min(b,end)
        if lo>=hi:
            result.append([a,b,label]);continue
        if label != patch['old']:
            raise ValueError('Expected original action differs')
        covered+=hi-lo
        if a<lo:result.append([a,lo,label])
        result.append([lo,hi,patch['new']])
        if hi<b:result.append([hi,b,label])
    if abs(covered-(end-start))>1e-8:
        raise ValueError('Patch includes originally unannotated time')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patches',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    patches=json.loads(args.patches.read_text(encoding='utf-8'))['patches']
    with (ROOT/'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig',newline='') as stream:
        frozen={r['video_id']:r for r in csv.DictReader(stream)}
    names=['public-videos-20261031.json','universal-actions-20261031.json']
    originals={name:json.loads((ROOT/'ml/annotations'/name).read_text(encoding='utf-8')) for name in names}
    original_hash={name:hashlib.sha256((ROOT/'ml/annotations'/name).read_bytes()).hexdigest() for name in names}
    location={key.split('/')[-1]:(name,key) for name,data in originals.items() for key in data['videos']}
    changes=[]
    for mode in ['train-only','reviewed-evaluation']:
        copies=copy.deepcopy(originals)
        for patch in patches:
            if patch['video'] not in frozen or patch['split'] != frozen[patch['video']]['split']:
                raise ValueError('Unknown video or split mismatch')
            if mode=='train-only' and patch['split']!='train':continue
            name,key=location[patch['video']]
            copies[name]['videos'][key]=replace_interval(copies[name]['videos'][key],patch)
            if mode=='reviewed-evaluation':changes.append({**patch,'source_file':name,'source_json_key':key})
        folder=args.output/mode;folder.mkdir()
        for name,data in copies.items():
            data['review_revision']={'kind':'AI visual correction; NOT teacher gold','source_sha256':original_hash[name],
                                     'mode':mode,'warning':'Use window-label overlay for matched evaluation; split-segment loader changes window sampling.'}
            (folder/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,digest in original_hash.items():
        assert hashlib.sha256((ROOT/'ml/annotations'/name).read_bytes()).hexdigest()==digest
    print(json.dumps({'patches':len(patches),'training':sum(p['split']=='train' for p in patches),
                      'heldout':sum(p['split']=='heldout' for p in patches),'original_hash':original_hash},indent=2))


if __name__=='__main__':
    main()
