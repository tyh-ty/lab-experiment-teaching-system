"""Select conservative per-experiment fusion from source OOF only; no fitting.

Uses protocol masks supplied by experiment metadata, not a window's true action.
The saved RGB OOF branch is a proxy for production v3, not its exact ensemble.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import train_universal_semantic_model as semantic
from hand_reliability_gate import experiment_ids, mask_for

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=[0.,.25,.5,.75,1.]


def scores(y,p):
    return semantic.score(y,p)


def choose(y,rgb,dino,video,source,fold):
    """Require source-balanced gain, no macro loss, and bounded source downside."""
    candidates=[]
    for weight in WEIGHTS:
        p=(1-weight)*rgb+weight*dino
        p/=p.sum(1,keepdims=True)
        by_source={str(s):scores(y[source==s],p[source==s]) for s in np.unique(source)}
        by_fold={str(int(f)):scores(y[fold==f],p[fold==f]) for f in np.unique(fold)}
        candidates.append({'weight_dino':weight,'pooled':scores(y,p),'sources':by_source,'folds':by_fold,
                           'source_balanced_accuracy':float(np.mean([r['accuracy'] for r in by_source.values()]))})
    control=candidates[0];eligible=[]
    enough=len(np.unique(source))>=3 and len(np.unique(fold))>=2
    for row in candidates[1:]:
        qualified=(enough and row['source_balanced_accuracy']>=control['source_balanced_accuracy']+.02
                   and row['pooled']['macro_recall']>=control['pooled']['macro_recall']
                   and all(row['sources'][s]['accuracy']>=ref['accuracy']-.05 for s,ref in control['sources'].items())
                   and all(row['folds'][f]['accuracy']>=ref['accuracy'] for f,ref in control['folds'].items()))
        row['eligible']=qualified
        if qualified:eligible.append(row)
    selected=max(eligible,key=lambda r:(r['source_balanced_accuracy'],-r['weight_dino'])) if eligible else control
    return {'selected':selected,'candidates':candidates,'source_count':len(np.unique(source)),
            'video_count':len(np.unique(video)),'fold_count':len(np.unique(fold)),
            'reason':'source guarded gain' if eligible else 'insufficient support or non-regression guards failed; retain v3'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oof',type=Path,default=ROOT/'output/dinov2-20261102/model/oof.npz')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with (ROOT/'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig',newline='') as stream:
        frozen={r['video_id']:r for r in csv.DictReader(stream)}
    with np.load(args.oof,allow_pickle=False) as data:
        y=data['truth'];vid=data['video'];fold=data['fold'];times=data['time'];actions=data['actions'].tolist()
        rgb=data['rgb'];dg=data['dino'];dh=data['dinohand']
    if actions!=semantic.ACTIONS or not (y.shape==vid.shape==fold.shape==times.shape):
        raise ValueError('OOF vocabulary/row identities differ')
    if set(map(str,np.unique(vid)))!={k for k,r in frozen.items() if r['split']=='train'}:
        raise ValueError('OOF training-video coverage differs')
    if y.dtype.kind not in 'iu' or ((y<0)|(y>=len(actions))).any() or not np.isfinite(times).all() or set(np.unique(fold))!={0,1,2}:
        raise ValueError('Invalid OOF labels, times or source folds')
    for p in [rgb,dg,dh]:
        if p.shape!=(len(y),len(actions)) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
            raise ValueError('Invalid OOF probabilities')
    source_folds={}
    for video in np.unique(vid):
        row=frozen[str(video)];picked=vid==video
        if row['split']!='train' or hashlib.sha256(y[picked].astype(np.int64).tobytes()+times[picked].astype(np.float64).tobytes()).hexdigest()!=row['labels_sha256']:
            raise ValueError('OOF split, labels or time changed')
        fs=np.unique(fold[picked])
        if len(fs)!=1:raise ValueError('Video spans folds')
        source=row['source']
        if source in {'BV164d9BfEor','BV1s64y1i747'}:source='electrical-suspected-series'
        if source in source_folds and source_folds[source]!=int(fs[0]):raise ValueError('Source spans folds')
        source_folds[source]=int(fs[0])
    pend=[{'id':k} for k,r in frozen.items() if 'simple-pendulum' in r['frames_dir']]
    mapping=experiment_ids(pend)
    experiment=np.asarray([mapping.get(str(v),'unknown') for v in vid])
    sources=np.asarray([('electrical-suspected-series' if frozen[str(v)]['source'] in {'BV164d9BfEor','BV1s64y1i747'} else frozen[str(v)]['source']) for v in vid])
    dino=(dg+dh)/2;results={}
    for exp in sorted(set(experiment)-{'unknown'}):
        pick=experiment==exp;keep=mask_for(exp)
        # Mask the raw fused probabilities, matching production; do not normalize experts first.
        r=rgb[pick]*keep;d=dino[pick]*keep
        if (r.sum(1)<=0).any() or (d.sum(1)<=0).any():raise ValueError('No context mass')
        results[exp]=choose(y[pick],r,d,vid[pick],sources[pick],fold[pick])
    output={'weights':{k:r['selected']['weight_dino'] for k,r in results.items()},'experiments':results,
            'unknown_context_weight_dino':0.,'temperature_if_fused':.9,'temperature_if_v3':1.,
            'source_oof_sha256':hashlib.sha256(args.oof.read_bytes()).hexdigest(),
            'selection':'Only original training-source OOF; thresholds fixed before this experiment heldout evaluation.',
            'limitations':['Method proposed after many earlier heldout looks; no claim of a fresh independent test.',
                           'RGB OOF is a single-head architecture proxy for deployed five-head v3.',
                           'OOF predictions trained on original weak labels; this route does not retrain corrected-label heads.',
                           'Development OOF selection, not nested unbiased meta-validation.']}
    (args.output/'selection.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(output['weights'],indent=2))


if __name__=='__main__':
    main()
