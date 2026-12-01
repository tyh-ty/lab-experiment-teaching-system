"""Train-source-OOF selection of experiment-aware view fusion; CPU only.

The experiment is supplied by metadata/UI, never inferred from a window's true label.
No final RGB/hand heads are retrained. Existing five-member arms are reused for evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
import evaluate_universal_steps as steps
import train_hand_context_model as hand
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, match_temperature, sharpen
from experiment_evaluation import build_protocol
from predict_universal_video import MODEL_DIR, load_members, restrict, window_times
from train_temporal_segmentation import FOLDS, SEED, fold_sources, window_head_probabilities

PACKAGE = ROOT / 'output/hand-crop-20261102'
POLICIES = ([{'mode':'old'}, {'mode':'normalize-first'}, {'mode':'missing-rgb'}]
            + [{'mode':'background-veto','threshold':t,'normalize_first':n}
               for t in [.5,.7,.9] for n in [False,True]]
            + [{'mode':'confident-rgb','threshold':t} for t in [.7,.9]])


def fuse_in_context(rgb, local, support, allowed, policy, background_index=0):
    """Fuse before/after context restriction; optional RGB confidence veto."""
    rgb = np.asarray(rgb); local = np.asarray(local); support = np.asarray(support)
    allowed = np.asarray(allowed, bool)
    if rgb.ndim != 2 or rgb.shape != local.shape or support.shape != (len(rgb),) or allowed.shape != (rgb.shape[1],):
        raise ValueError('Probability/support/context shape mismatch')
    if not np.isfinite(rgb).all() or not np.isfinite(local).all() or (rgb < 0).any() or (local < 0).any():
        raise ValueError('Invalid probabilities')
    if not np.allclose(rgb.sum(1),1,atol=1e-5) or not np.allclose(local.sum(1),1,atol=1e-5):
        raise ValueError('Expected normalized global probability rows')
    if not np.isfinite(support).all() or ((support < 0) | (support > 1)).any():
        raise ValueError('Invalid hand context support')
    def masked(p):
        values = np.where(allowed[None,:],p,0)
        mass = values.sum(1,keepdims=True)
        if (mass <= 0).any():
            raise ValueError('No allowed probability mass')
        return values / mass
    rg, lo = masked(rgb), masked(local)
    old = masked((rgb+local)/2)
    normalized = (rg+lo)/2
    mode = policy['mode']
    if mode == 'old':
        return old
    if mode == 'normalize-first':
        return normalized
    if mode == 'missing-rgb':
        return np.where((support == 0)[:,None],rg,old)
    if mode == 'background-veto':
        threshold = policy['threshold']
        result = normalized if policy['normalize_first'] else old
        veto = (rg.argmax(1)==background_index) & (rg[:,background_index]>=threshold)
        return np.where(veto[:,None],rg,result)
    if mode == 'confident-rgb':
        return np.where((rg.max(1)>=policy['threshold'])[:,None],rg,normalized)
    raise ValueError(f'Unknown gate: {mode}')


def mask_for(experiment):
    protocol = build_protocol(experiment)
    names = {'background',*(label for step in protocol['steps'] for label in step['acceptedLabels'])}
    return np.isin(semantic.ACTIONS,list(names))


def dump(folder,name,value):
    (folder/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def cached_rgb(spec,cache,backbone,device):
    return np.load(cache/f'{spec.dataset_id}.npy',allow_pickle=False)


def experiment_ids(pendulum):
    result={v['id']:'mechanics' for v in pendulum}
    public=json.loads((ROOT/'ml/annotations/public-videos-20261031.json').read_text(encoding='utf-8'))
    for path in public['videos']:
        experiment,video=path.split('/',1)
        result[video]=experiment
    reviewed=json.loads((ROOT/'ml/annotations/universal-actions-20261031.json').read_text(encoding='utf-8'))
    for path in reviewed['videos']:
        name=path.rsplit('/',1)[-1]
        for prefix,experiment in [('titration','titration'),('microscope','microscope'),('dna','dna')]:
            if name.startswith(prefix):
                result[name]=experiment
    return result


def metrics(y,p):
    return semantic.score(y,p)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reuse-oof',type=Path)
    parser.add_argument('--allow-legacy-oof',action='store_true',help='Explicitly trust own older OOF lacking time metadata; not arbitrary caches')
    parser.add_argument('--global-arm',choices=['control','v3'],default='control')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    out=args.output;start=time.monotonic();torch.set_num_threads(2)
    device=torch.device('cpu');semantic.rgb_features=cached_rgb
    at,av=semantic.annotated_videos(None,device)
    pt,pv=semantic.pendulum_videos(None,device)
    train=at+pt;tests=av+pv;mapping=experiment_ids(pt+pv)
    with (ROOT/'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig',newline='') as stream:
        frozen={r['video_id']:r for r in csv.DictReader(stream)}
    for v in train+tests:
        digest=hashlib.sha256(v['labels'].tobytes()+v['times'].tobytes()).hexdigest()
        if digest!=frozen[v['id']]['labels_sha256']:
            raise ValueError(f'Frozen label/time catalog changed: {v["id"]}')
    inputs=hand.Inputs(PACKAGE/'features',train+tests)
    dump(out,'plan.json',{'policies':POLICIES,'device':'cpu','threads':2,'global_arm':args.global_arm,
         'training':'Six temporary OOF heads only; no final heads retrained.',
         'selection':'Best pooled context accuracy; macro >= old-.005 and each fold accuracy >= old-.01.',
         'limitations':'Method proposed after redox/real-video failures were seen; repeated diagnostic, not new test.'})
    records=[]
    if args.reuse_oof is not None:
        index=json.loads((args.reuse_oof/'oof-index.json').read_text(encoding='utf-8'))
        catalog={v['id']:v for v in train}
        with np.load(args.reuse_oof/'oof.npz',allow_pickle=False) as stored:
            for i,row in enumerate(index):
                if row['video'] not in catalog or mapping[row['video']]!=row['experiment']:
                    raise ValueError('Reused OOF does not match training catalog')
                item={**row,**{k:stored[f'{i}__{k}'] for k in ['truth','rgb','hand','support']}}
                if not np.array_equal(item['truth'],catalog[row['video']]['labels']):
                    raise ValueError('Reused OOF labels differ')
                if f'{i}__times' not in stored and not args.allow_legacy_oof:
                    raise ValueError('Legacy OOF lacks times; explicitly trust own cache or regenerate OOF')
                item['times']=(stored[f'{i}__times'] if f'{i}__times' in stored else catalog[row['video']]['times'])
                if not np.array_equal(item['times'],catalog[row['video']]['times']):
                    raise ValueError('Reused OOF time rows differ')
                records.append(item)
    else:
        for fold,held in enumerate(fold_sources(train,FOLDS,SEED)):
            inner=[v for v in train if v['source'] not in held]
            outer=[v for v in train if v['source'] in held and v['id'] in mapping]
            models={}
            for arm in ['rgb','hand']:
                models[arm]=hand.fit_arm(inner,inputs,arm,device,SEED+fold)
                print('OOF fit',fold,arm,flush=True)
            for v in outer:
                experiment=mapping[v['id']]
                hx=inputs(v,'hand')
                records.append({'video':v['id'],'fold':fold,'experiment':experiment,'truth':v['labels'],'times':v['times'],
                                'rgb':hand.probabilities([models['rgb']],inputs(v,'rgb'),device),
                                'hand':hand.probabilities([models['hand']],hx,device),'support':hx[:,-1]})
    expected_fold={v['id']:i for i,held in enumerate(fold_sources(train,FOLDS,SEED))
                   for v in train if v['source'] in held and v['id'] in mapping}
    if len(records)!=len(expected_fold) or {r['video'] for r in records}!=set(expected_fold):
        raise ValueError('OOF coverage differs from known-context training catalog')
    if any(r['fold']!=expected_fold[r['video']] for r in records):
        raise ValueError('OOF source-fold assignment differs')
    # Unambiguous arrays saved for future read-only gate analysis without repeated fitting.
    packed={}
    for i,r in enumerate(records):
        for k in ['truth','rgb','hand','support','times']:
            packed[f'{i}__{k}']=r[k]
    np.savez_compressed(out/'oof.npz',**packed)
    dump(out,'oof-index.json',[{k:r[k] for k in ['video','fold','experiment']} for r in records])
    truth=np.concatenate([r['truth'] for r in records]);folds=np.concatenate([np.full(len(r['truth']),r['fold']) for r in records])
    reference=np.concatenate([restrict(r['rgb'],semantic.ACTIONS,
                    [semantic.ACTIONS[i] for i in np.flatnonzero(mask_for(r['experiment']))]) for r in records])
    evaluated=[];all_predictions=[]
    for policy in POLICIES:
        p=np.concatenate([fuse_in_context(r['rgb'],r['hand'],r['support'],mask_for(r['experiment']),policy) for r in records])
        all_predictions.append(p)
        evaluated.append({'policy':policy,'pooled':metrics(truth,p),
                          'folds':[metrics(truth[folds==i],p[folds==i]) for i in range(3)]})
    control=evaluated[0]
    qualified=[i for i,row in enumerate(evaluated) if row['pooled']['macro_recall']>=control['pooled']['macro_recall']-.005
               and all(a['accuracy']>=b['accuracy']-.01 for a,b in zip(row['folds'],control['folds']))]
    index=max(qualified,key=lambda i:evaluated[i]['pooled']['accuracy'])
    selected=evaluated[index];temperature=match_temperature(all_predictions[index],reference)
    dump(out,'selection.json',{'selected':selected,'temperature':temperature,'all_cv':evaluated,
                              'locked_before_final_test':True,'known_context_videos':len(records)})
    print('selected',selected['policy'],temperature,flush=True)
    members={'hand':load_arm(PACKAGE/'model','hand',device)}
    if args.global_arm=='control':
        members['rgb']=load_arm(PACKAGE/'model','rgb',device)
    else:
        members['rgb'],_actions=load_members(MODEL_DIR,device)
        if _actions!=semantic.ACTIONS:
            raise ValueError('Production action vocabulary differs')
    labels=[];window_p=[];step_cache={};per_video={};legacy_y=[];legacy_p=[];clean_y=[];clean_p=[]
    saved={}
    for v in tests:
        if v['id'] not in mapping:
            continue
        exp=mapping[v['id']];times_dense=window_times(len(v['rgb']))
        combined=np.unique(np.concatenate([v['times'],times_dense]))
        temporary={'rgb':v['rgb'],'times':combined}
        hx=inputs(temporary,'hand')
        p_rgb=(hand.probabilities(members['rgb'],inputs(temporary,'rgb'),device) if args.global_arm=='control'
               else window_head_probabilities(members['rgb'],temporary,device))
        p_hand=hand.probabilities(members['hand'],hx,device)
        context=fuse_in_context(p_rgb,p_hand,hx[:,-1],mask_for(exp),selected['policy'])
        context=sharpen(context,temperature['temperature'])
        il=np.searchsorted(combined,v['times']);idense=np.searchsorted(combined,times_dense)
        step_cache[id(v['rgb'])]=(context[idense],times_dense)
        if exp!='mechanics' and v['id']!=semantic.SAME_SESSION:
            labels.append(v['labels']);window_p.append(context[il])
            per_video[v['id']]=metrics(v['labels'],context[il])
        if exp=='mechanics':
            keep=np.zeros(26,bool)
            keep[[semantic.ACTIONS.index(a) for a in semantic.PENDULUM_TO_ACTION.values()]]=True
            legacy=fuse_in_context(p_rgb[il],p_hand[il],hx[il,-1],keep,selected['policy'])
            legacy_y.append(v['labels']);legacy_p.append(legacy)
            if v['source'] not in {'BV13HmhBxELP','BV16Q7wzTEHB'}:
                clean_y.append(v['labels']);clean_p.append(legacy)
        saved[v['id']+'__context_windows']=context[il]
        saved[v['id']+'__context_dense']=context[idense]
        saved[v['id']+'__truth']=v['labels']
        print('test',v['id'],flush=True)
    steps.classify=lambda rgb,_members,_device:step_cache[id(rgb)]
    results=[steps.evaluate_video(v,mapping[v['id']],[],device,semantic.ACTIONS) for v in tests if v['id'] in mapping]
    baseline=json.loads((PACKAGE/'model/report.json').read_text(encoding='utf-8'))['baseline_v3']
    report={'selected':selected,'temperature':temperature,'global_arm':args.global_arm,
            'other_context':metrics(np.concatenate(labels),np.concatenate(window_p)),
            'pendulum_legacy6':metrics(np.concatenate(legacy_y),np.concatenate(legacy_p)),
            'pendulum_legacy6_clean':metrics(np.concatenate(clean_y),np.concatenate(clean_p)),
            'steps':steps.summarize(results),'step_results':results,'per_video_context':per_video,
            'baseline_v3':{k:baseline[k] for k in ['other_restricted_to_experiment','pendulum','pendulum_excluding_suspect_sources','steps']},
            'final_heads_retrained':0,'temporary_oof_heads_fitted':0 if args.reuse_oof is not None else 6,
            'legacy_oof_trust_explicit':bool(args.allow_legacy_oof),
            'elapsed_seconds':time.monotonic()-start,
            'limitations':['Known repeatedly inspected public diagnostic and weak labels.',
                           'OOF temporary heads trained on CPU; final existing five-member arms came from earlier training.',
                           'Context selection omits training videos without trustworthy experiment metadata; all train videos still fit heads.',
                           'Legacy-six pendulum uses diagnostic six-class mask, whereas page steps use protocol actions+background.',
                           'No fresh real-video test is performed here; prior hand candidate failed one actual-upload case.']}
    if args.global_arm=='v3':
        report['limitations'].append('Retaining production RGB expert proposed after control-arm regression; OOF proxy is same RGB architecture, not exact deployed full-data head.')
    np.savez_compressed(out/'predictions.npz',**saved)
    dump(out,'report.json',report)
    print(json.dumps({k:report[k] for k in ['other_context','pendulum_legacy6','pendulum_legacy6_clean','steps','elapsed_seconds']},indent=2))


if __name__=='__main__':
    main()
