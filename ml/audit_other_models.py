import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for m in ('electricity-real33-b3d400-joint', 'pendulum-round5', 'pendulum-round5-masked'):
    p = ROOT / 'backend/models' / m / 'DEPLOYMENT.json'
    if not p.exists():
        print(m, 'MISSING'); continue
    d = json.loads(p.read_text(encoding='utf-8'))
    bm = d.get('benchmarks', {})
    print('===', m, '===')
    print('  keys:', list(bm.keys()))
    for k, v in bm.items():
        if isinstance(v, dict):
            wa = v.get('window_acc')
            if wa:
                print(f'  {k}: window_acc={wa}')
