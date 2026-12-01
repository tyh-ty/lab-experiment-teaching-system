"""Export reviewed target overlays on the ORIGINAL frozen window grid, without fitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import train_universal_semantic_model as semantic
from build_reviewed_label_copy import overlay_window_labels

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patches',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    patches=json.loads(args.patches.read_text(encoding='utf-8'))['patches']
    with (ROOT/'output/dataset-audit-20261102-claude/split.csv').open(encoding='utf-8-sig',newline='') as stream:
        frozen={r['video_id']:r for r in csv.DictReader(stream)}
    source=ROOT/'output/dinov2-20261102/model/oof.npz'
    with np.load(source,allow_pickle=False) as stored:
        y=stored['truth'];times=stored['time'];videos=stored['video'];actions=stored['actions'].tolist()
    assert actions==semantic.ACTIONS
    reviewed=y.copy();by_video=[]
    for video in np.unique(videos):
        picked=videos==video;row=frozen[str(video)]
        assert row['split']=='train'
        digest=hashlib.sha256(y[picked].astype(np.int64).tobytes()+times[picked].astype(np.float64).tobytes()).hexdigest()
        assert digest==row['labels_sha256']
        reviewed[picked]=overlay_window_labels({'id':str(video),'labels':y[picked],'times':times[picked]},
                                               [p for p in patches if p['split']=='train'],actions)
        changed=int((reviewed[picked]!=y[picked]).sum())
        if changed:by_video.append({'video':str(video),'split':'train','changed_windows':changed})
    np.savez_compressed(args.output/'training-target-overlay.npz',original_truth=y,reviewed_truth=reviewed,
                        time=times,video=videos,actions=actions)
    annotated={}
    for name in ['public-videos-20261031.json','universal-actions-20261031.json']:
        data=json.loads((ROOT/'ml/annotations'/name).read_text(encoding='utf-8'))
        annotated.update({k.split('/')[-1]:v for k,v in data['videos'].items()})
    pack={}
    for video in sorted({p['video'] for p in patches if p['split']=='heldout'}):
        row=frozen[video];labels=[];tt=[]
        for a,b,action in annotated[video]:
            for tick in range(round(a*10)+11,min(round(b*10),int(row['feature_frames'])*2)):
                labels.append(actions.index(action));tt.append(tick/10)
        original=np.asarray(labels,np.int64);time=np.asarray(tt,np.float64)
        assert hashlib.sha256(original.tobytes()+time.tobytes()).hexdigest()==row['labels_sha256']
        updated=overlay_window_labels({'id':video,'labels':original,'times':time},patches,actions)
        for key,value in [('original_truth',original),('reviewed_truth',updated),('time',time)]:pack[video+'__'+key]=value
        by_video.append({'video':video,'split':'heldout','changed_windows':int((updated!=original).sum())})
    np.savez_compressed(args.output/'reviewed-heldout-target-overlay.npz',**pack)
    with (ROOT/'output/dataset-audit-20261102-claude/sample-attribution.csv').open(encoding='utf-8-sig',newline='') as stream:
        pending=[r for r in csv.DictReader(stream) if r['verdict'] in {'wrong','unsure'}]
    with (args.output/'prior-weak-action-pending.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pending[0]));writer.writeheader();writer.writerows(pending)
    summary={'patches':len(patches),'training_patches':sum(p['split']=='train' for p in patches),
             'heldout_patches':sum(p['split']=='heldout' for p in patches),
             'training_changed_windows':int((reviewed!=y).sum()),'by_video':by_video,
             'pending_previous_weak_action_frames':len(pending),'teacher_confirmed':False,
             'source_oof_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'limitations':['No teacher gold; AI visuals only, sparse contact sheets do not establish subsecond boundaries.',
                            'Training/evaluation target corrections exported separately. Do not mix the reviewed evaluation with historical baseline scores.',
                            'Window identity preserved. Do not reload split JSON segments with the old warm-up sampler.',
                            'No models trained; target cleanup alone is not measured model-accuracy improvement.']}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
