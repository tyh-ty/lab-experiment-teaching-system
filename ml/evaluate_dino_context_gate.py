"""CPU-only frozen DINO gate evaluation; cached features, no fitting or encoding.

This is a second adaptive heldout inspection after the original DINO report,
not a fresh independent test. Selection uses source OOF, never heldout labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import hand_reliability_gate as gate
import train_hand_context_model as hand
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, sharpen
from compare_on_real_video import judged
from predict_universal_video import window_times
from train_temporal_segmentation import allowed_for

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'output/dinov2-20261102'


def infer(path, times, models, device):
    with np.load(path, allow_pickle=False) as data:
        global_features, local, present = data['global'], data['hand'], data['present']
    if global_features.ndim != 2 or local.shape != (len(global_features), 768) or present.shape != (len(global_features),):
        raise ValueError('Cached feature shape mismatch')
    x = semantic.window_inputs({'rgb': global_features, 'times': times}, semantic.ARM)
    hx = hand.hand_inputs(len(global_features), times, local, present)
    return (hand.probabilities(models['dino'], x, device),
            hand.probabilities(models['dinohand'], hx, device), hx[:, -1], len(global_features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    if (selection['global_key'], selection['local_key']) != ('dino', 'dinohand'):
        raise ValueError('Selection branch mismatch')
    policy = selection['selected']['policy']
    temperature = selection['temperature']['temperature']
    config = json.loads((WORK/'candidate/config.json').read_text(encoding='utf-8'))
    if config['actions'] != semantic.ACTIONS or config['arms'] != ['dino', 'dinohand']:
        raise ValueError('Candidate vocabulary/branch mismatch')
    device = torch.device('cpu'); torch.set_num_threads(2)
    models = {arm: load_arm(WORK/'candidate', arm, device) for arm in config['arms']}
    if any(len(m) != config['members'] for m in models.values()):
        raise ValueError('Candidate member count mismatch')
    semantic.rgb_features = gate.cached_rgb
    at, av = semantic.annotated_videos(None, device)
    pt, pv = semantic.pendulum_videos(None, device)
    tests = av + pv; mapping = gate.experiment_ids(pt + pv)
    with (ROOT/'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig', newline='') as stream:
        frozen = {row['video_id']: row for row in csv.DictReader(stream)}
    if {v['id'] for v in tests} != {k for k, r in frozen.items() if r['split'] != 'train'}:
        raise ValueError('Heldout video set differs from frozen catalog')
    for v in at + pt + tests:
        if hashlib.sha256(v['labels'].tobytes()+v['times'].tobytes()).hexdigest() != frozen[v['id']]['labels_sha256']:
            raise ValueError('Frozen labels/times differ: '+v['id'])

    def fused(a, b, support, mask):
        p = sharpen(gate.fuse_in_context(a, b, support, mask, policy), temperature)
        p[:, ~mask] = 0
        return p / p.sum(1, keepdims=True)

    ys=[]; ps=[]; pend_y=[]; pend_p=[]; clean_y=[]; clean_p=[]
    per_video={}; cache={}; saved={}; redox={}
    for v in tests:
        if v['id'] not in mapping:
            continue
        exp=mapping[v['id']]; dense=window_times(len(v['rgb']))
        times=np.unique(np.concatenate([v['times'], dense]))
        a,b,s,n=infer(WORK/'features'/f"{v['id']}.npz",times,models,device)
        if n != len(v['rgb']):
            raise ValueError('DINO/RGB frame counts differ')
        il=np.searchsorted(times,v['times']); it=np.searchsorted(times,dense)
        mask=gate.mask_for(exp); p=fused(a,b,s,mask)
        cache[id(v['rgb'])]=(p[it],dense)
        per_video[v['id']]=gate.metrics(v['labels'],p[il])
        if exp!='mechanics' and v['id']!=semantic.SAME_SESSION:
            ys.append(v['labels']);ps.append(p[il])
        if exp=='mechanics':
            keep=np.isin(semantic.ACTIONS,list(semantic.PENDULUM_TO_ACTION.values()))
            legacy=fused(a[il],b[il],s[il],keep)
            pend_y.append(v['labels']);pend_p.append(legacy)
            if frozen[v['id']]['independent']=='yes':
                clean_y.append(v['labels']);clean_p.append(legacy)
        if v['id']=='BV1xa1hYHE6C':
            old=sharpen((a[il]+b[il])/2,config['temperature'])
            restricted=old*mask; restricted/=restricted.sum(1,keepdims=True)
            for name,values in [('original_raw',old),('original_context',restricted),('gate_context',p[il])]:
                predicted=values.argmax(1)
                redox[name]={'metrics':gate.metrics(v['labels'],values),
                    'by_action':{semantic.ACTIONS[int(c)]:{'windows':int((v['labels']==c).sum()),
                    'correct':int(((v['labels']==c)&(predicted==c)).sum()),
                    'predicted':{semantic.ACTIONS[int(k)]:int(z) for k,z in zip(*np.unique(predicted[v['labels']==c],return_counts=True))}}
                    for c in np.unique(v['labels'])}}
        saved[v['id']+'__context']=p[il];saved[v['id']+'__truth']=v['labels']
        print('evaluated',v['id'],flush=True)
    gate.steps.classify=lambda rgb,_members,_device:cache[id(rgb)]
    results=[gate.steps.evaluate_video(v,mapping[v['id']],[],device,semantic.ACTIONS) for v in tests if v['id'] in mapping]
    review=json.loads((ROOT/'output/user-pendulum-review-20261031/ai-confirmed-segments.json').read_text(encoding='utf-8'))
    vid=review['video']['id'];path=WORK/'real-video-features'/f'{vid}.npz'
    with np.load(path,allow_pickle=False) as data:
        times=window_times(len(data['global']))
    a,b,s,_=infer(path,times,models,device)
    intervals=[{'start_s':r['start_s'],'end_s':r['end_s'],'action':r['label_id']} for r in review['segments'] if r['label_id'] in semantic.ACTIONS]
    actual={'original_reconstructed':judged('original',sharpen((a+b)/2,config['temperature']),times,intervals,allowed_for('mechanics')),
            'gate':judged('gate',fused(a,b,s,gate.mask_for('mechanics')),times,intervals,allowed_for('mechanics'))}
    original=json.loads((WORK/'model/report.json').read_text(encoding='utf-8'))
    check={key:actual['original_reconstructed'][key]==original['real_upload']['candidate'][key]
           for key in ['intervals','observations','evidence_outside_reviewed_intervals','score','steps']}
    check['redox_raw_correct']=(redox['original_raw']['metrics']['correct']==
                               original['candidate']['per_video']['BV1xa1hYHE6C']['correct'])
    if not all(check.values()):
        raise ValueError(f'Frozen candidate reconstruction differs: {check}')
    gate.dump(args.output,'reconstruction-check.json',check)
    report={'selection':selection,'other_context':gate.metrics(np.concatenate(ys),np.concatenate(ps)),
        'pendulum_legacy6':gate.metrics(np.concatenate(pend_y),np.concatenate(pend_p)),
        'pendulum_legacy6_clean':gate.metrics(np.concatenate(clean_y),np.concatenate(clean_p)),
        'steps':gate.steps.summarize(results),'step_results':results,'per_video_context':per_video,
        'redox':redox,'real_upload':actual,'heldout_inspection':'Second adaptive gate evaluation after original DINO report; repeatedly inspected weak labels, not fresh test.',
        'cost':{'device':'cpu','threads':2,'heads_loaded':sum(map(len,models.values())),'heads_trained':0,'frames_encoded':0},
        'limitations':['AI labels and AI-reviewed real intervals are not teacher gold.',
                       'Outside reviewed intervals is not automatically a false positive.',
                       'Legacy-six pendulum differs from page protocol actions plus background.',
                       'Feature count alignment checked; cached features lack content identity hashes.']}
    gate.dump(args.output,'report.json',report)
    np.savez_compressed(args.output/'predictions.npz',**saved)
    print(json.dumps({k:report[k] for k in ['other_context','pendulum_legacy6','pendulum_legacy6_clean','steps','real_upload']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
