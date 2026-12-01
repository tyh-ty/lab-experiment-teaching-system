"""Evaluate a locked OOF route using frozen heads/caches on CPU, no new fitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import hand_reliability_gate as gate
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, sharpen
from compare_on_real_video import judged
from evaluate_dino_context_gate import infer
from predict_universal_video import MODEL_DIR, load_members, restrict, window_times
from train_temporal_segmentation import allowed_for, window_head_probabilities

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'output/dinov2-20261102'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    locked=args.selection.read_bytes();selection=json.loads(locked)
    weights=selection['weights'];torch.set_num_threads(2);device=torch.device('cpu')
    semantic.rgb_features=gate.cached_rgb
    _,av=semantic.annotated_videos(None,device);pt,pv=semantic.pendulum_videos(None,device)
    tests=av+pv;mapping=gate.experiment_ids(pt+pv)
    with (ROOT/'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig',newline='') as stream:
        frozen={r['video_id']:r for r in csv.DictReader(stream)}
    assert {v['id'] for v in tests}=={k for k,r in frozen.items() if r['split']=='heldout'}
    audit=json.loads((ROOT/'output/blend-audit-20261102-claude/report.json').read_text(encoding='utf-8'))
    baseline_rows=audit['v3']['rows']
    models={arm:load_arm(WORK/'candidate',arm,device) for arm in ['dino','dinohand']}
    v3_members,actions=load_members(MODEL_DIR,device)
    if actions!=semantic.ACTIONS:raise ValueError('Action vocabulary mismatch')
    predictions={};results=[];per_video={};saved={}
    cache_path=ROOT/'output/blend-hardening-20261102-antigravity/window_probabilities.npz'
    with np.load(cache_path,allow_pickle=False) as cache:
        for v in tests:
            video=v['id'];exp=mapping.get(video,'unknown');weight=weights.get(exp,0.)
            if hashlib.sha256(v['labels'].tobytes()+v['times'].tobytes()).hexdigest()!=frozen[video]['labels_sha256']:
                raise ValueError('Frozen labels or times changed')
            if not np.array_equal(cache['labels_'+video],v['labels']):raise ValueError('Cache label mismatch')
            if weight==0:
                predictions[video]=cache[f'test_{video}_v3']
                if video in baseline_rows:results.append(baseline_rows[video])
            else:
                dense=window_times(len(v['rgb']));combined=np.unique(np.concatenate([v['times'],dense]))
                a,b,_,n=infer(WORK/'features'/f'{video}.npz',combined,models,device)
                if n!=len(v['rgb']):raise ValueError('Feature count differs')
                rgb=window_head_probabilities(v3_members,{'rgb':v['rgb'],'times':combined},device)
                p=sharpen((1-weight)*rgb+weight*(a+b)/2,selection['temperature_if_fused'])
                il=np.searchsorted(combined,v['times']);it=np.searchsorted(combined,dense)
                predictions[video]=p[il]
                # New dense inference only for changed routes. Unchanged v3 steps reused exactly.
                gate.steps.classify=lambda _rgb,_members,_device,p=p,it=it,dense=dense:(p[it],dense)
                if video in baseline_rows:
                    results.append(gate.steps.evaluate_video(v,exp,[],device,actions))
                saved[video+'__dense']=p[it];saved[video+'__dense_times']=dense
            per_video[video]={'experiment':exp,'weight_dino':weight,
                              'raw':semantic.score(v['labels'],predictions[video])}
            saved[video+'__windows']=predictions[video];saved[video+'__truth']=v['labels'];saved[video+'__times']=v['times']
            print('test',video,'weight',weight,flush=True)
        review=json.loads((ROOT/'output/user-pendulum-review-20261031/ai-confirmed-segments.json').read_text(encoding='utf-8'))
        intervals=[{'start_s':r['start_s'],'end_s':r['end_s'],'action':r['label_id']} for r in review['segments'] if r['label_id'] in actions]
        real_weight=weights.get('mechanics',0.)
        real_key={0.:'upload_v3',.5:'upload_blend_50_50',1.:'upload_dino_candidate'}.get(real_weight)
        if real_key is None:raise ValueError('No exact cached real-video route for this weight; do not approximate')
        with np.load(WORK/'real-video-features'/f"{review['video']['id']}.npz",allow_pickle=False) as data:
            times=window_times(len(data['global']))
        real_p=cache[real_key]
        if real_p.shape!=(len(times),len(actions)) or not np.isfinite(real_p).all() or (real_p<0).any() or not np.allclose(real_p.sum(1),1,atol=1e-5):
            raise ValueError('Invalid actual-upload probabilities')
        actual=judged('source-oof-route',real_p,times,intervals,allowed_for('mechanics'))
    scopes={
        'pendulum_all':pv,'pendulum_clean':[v for v in pv if frozen[v['id']]['independent']=='yes'],
        'other_all':av,'other_clean':[v for v in av if frozen[v['id']]['independent']=='yes'],
        'page_other':[v for v in av if v['id'] in mapping and v['id']!=semantic.SAME_SESSION]}
    metrics={}
    for scope,videos in scopes.items():
        yy=[];pp=[]
        for v in videos:
            p=predictions[v['id']]
            if scope.startswith('pendulum'):
                keep=np.isin(actions,list(semantic.PENDULUM_TO_ACTION.values()));p=p*keep
            elif scope=='page_other':p=restrict(p,actions,allowed_for(mapping[v['id']]))
            yy.append(v['labels']);pp.append(p)
        metrics[scope]=semantic.score(np.concatenate(yy),np.concatenate(pp))
    other=scopes['other_clean'];truth=np.concatenate([v['labels'] for v in other]);prob=np.concatenate([predictions[v['id']] for v in other]);pred=prob.argmax(1)
    weak={action:float((pred[truth==actions.index(action)]==actions.index(action)).mean())
          for action in ['wire_connect','pull_scale','heat','weigh','drip_titrate']}
    clean_steps=[r for r in results if frozen[r['video']]['independent']=='yes']
    assert len(results)==len(baseline_rows)==19
    redox='BV1xa1hYHE6C';v=next(v for v in tests if v['id']==redox)
    p=restrict(predictions[redox],actions,allowed_for('redox'));drip=v['labels']==actions.index('drip_titrate')
    redox_detail={'raw':per_video[redox]['raw'],'page':semantic.score(v['labels'],p),
                 'drip_windows':int(drip.sum()),'drip_to_pour_page':int((p[drip].argmax(1)==actions.index('pour_transfer')).sum())}
    report={'selection':selection,'selection_sha256':hashlib.sha256(locked).hexdigest(),'metrics':metrics,
            'steps':gate.steps.summarize(results),'steps_clean':gate.steps.summarize(clean_steps),'step_results':results,
            'per_video':per_video,'weak_recall':weak,'redox':redox_detail,'real_upload':actual,
            'source_probability_cache_sha256':hashlib.sha256(cache_path.read_bytes()).hexdigest(),
            'cost':{'device':'cpu','threads':2,'models_trained':0,'video_frames_encoded':0,
                    'new_dense_inference_videos':sum(weights.get(mapping.get(v['id'],'unknown'),0.)>0 for v in tests)},
            'limitations':selection['limitations']+['Unchanged baseline steps and real probabilities reused from prior audit; no independent new video.',
                                                 'Owner probability cache lacks explicit time/action metadata; relies on producing protocol and frozen label checks.']}
    if args.selection.read_bytes()!=locked:raise ValueError('Selection changed during evaluation')
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(args.output/'predictions.npz',**saved)
    print(json.dumps({k:report[k] for k in ['metrics','steps','steps_clean','weak_recall','redox','real_upload','cost']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
