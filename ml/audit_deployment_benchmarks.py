"""Inspect all DEPLOYMENT.json benchmark structures for _PROTOCOL_ACCURACY migration."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    'physics-force-v5-wave5': ['parallelogram', 'hooke_spring'],
    'wetlab-v5-wave4':        ['dna', 'thermodynamics', 'titration'],
    'microscope-v5-wave5':    ['microscope'],
    'optics-v5-wave6':        ['optics'],
    'chem-v5-wave7':          ['redox', 'organic', 'precipitation'],
    'bio-v5-wave7':           ['enzyme', 'cell'],
}

for model_name, exps in MODELS.items():
    p = ROOT / 'backend/models' / model_name / 'DEPLOYMENT.json'
    if not p.exists():
        print(f'{model_name}: MISSING DEPLOYMENT.json')
        continue
    d = json.loads(p.read_text(encoding='utf-8'))
    bm = d.get('benchmarks', {})
    print(f'\n=== {model_name} ===')
    print(f'  benchmark top-level keys: {list(bm.keys())}')
    for exp in exps:
        c2    = (bm.get('confirm_v2_by_experiment') or {}).get(exp)
        blind = (bm.get('blind_by_experiment') or {}).get(exp)
        # look for any *blind* sub-key
        wave_blinds = {}
        for k, v in bm.items():
            if 'blind' in k and isinstance(v, dict) and exp in v:
                wave_blinds[k] = v[exp].get('window_acc')
        c2_wa = round(c2['window_acc'], 6) if c2 else None
        b_wa  = round(blind['window_acc'], 6) if blind else None
        print(f'  {exp}:')
        print(f'    confirm_v2_by_experiment.window_acc = {c2_wa}')
        print(f'    blind_by_experiment.window_acc      = {b_wa}')
        for wk, wv in wave_blinds.items():
            print(f'    {wk}.window_acc = {round(wv,6) if wv else None}')
