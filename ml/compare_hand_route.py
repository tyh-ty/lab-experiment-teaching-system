"""Fixed experiment-ID routing: hand candidate for mechanics, v3 elsewhere.

This is a diagnostic proposal, not a production default switch. Reports reuse frozen
results without fitting, inference, or choosing a model from the video's true labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / 'output/hand-crop-20261102'


def use_hand_model(experiment_id: str, *, enabled: bool = False) -> bool:
    """Explicit opt-in; other and unknown experiments always keep v3."""
    return enabled and experiment_id == 'mechanics'


def summarize(videos: list[dict]) -> dict:
    steps = [step for video in videos for step in video['steps']]
    hit = sum(s['truth'] and s['detected'] for s in steps)
    miss = sum(s['truth'] and not s['detected'] for s in steps)
    false = sum(not s['truth'] and s['detected'] for s in steps)
    reject = sum(not s['truth'] and not s['detected'] for s in steps)
    scored = [v for v in videos if v['auto_score'] is not None and v['label_score'] is not None]
    gaps = [abs(v['auto_score'] - v['label_score']) for v in scored]
    return {'steps': len(steps), 'step_agreement': (hit + reject) / len(steps),
            'hit': hit, 'miss': miss, 'false': false, 'reject': reject,
            'videos_scored': len(scored), 'mean_score_gap': sum(gaps) / len(gaps) if gaps else None,
            'within_10_points': sum(gap <= 10 for gap in gaps)}


def compare(base: dict, hand: dict) -> dict:
    by_id = {v['video']: v for v in hand['step_results']}
    routed = []
    for video in base['step_results']:
        alternative = by_id[video['video']]
        assert video['experiment'] == alternative['experiment']
        assert [(s['step'], s['truth']) for s in video['steps']] == [(s['step'], s['truth']) for s in alternative['steps']]
        routed.append(alternative if use_hand_model(video['experiment'], enabled=True) else video)
    fields = ['pendulum', 'pendulum_excluding_suspect_sources', 'other',
              'other_excluding_background', 'other_restricted_to_experiment']
    result = {field: hand[field] if field.startswith('pendulum') else base[field] for field in fields}
    result['steps'] = summarize(routed)
    result['step_results'] = routed
    result['other_per_action'] = base['per_action']
    common = [(old, new) for old, new in zip(base['step_results'], routed)
              if old['auto_score'] is not None and new['auto_score'] is not None]
    result['paired_scores'] = {
        'videos': len(common),
        'baseline_mean_gap': sum(abs(a['auto_score'] - a['label_score']) for a, _ in common) / len(common),
        'routed_mean_gap': sum(abs(b['auto_score'] - b['label_score']) for _, b in common) / len(common)}
    assert result['other'] == base['other']
    assert result['other_restricted_to_experiment'] == base['other_restricted_to_experiment']
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base_path = REPORT_ROOT / 'model/report.json'
    hand_path = REPORT_ROOT / 'calibrated/report.json'
    original = json.loads(base_path.read_text(encoding='utf-8'))
    calibrated = json.loads(hand_path.read_text(encoding='utf-8'))
    baseline = original['baseline_v3']
    hand = calibrated['candidate']
    result = compare(baseline, hand)
    report = {'route': 'explicit opt-in mechanics->calibrated-hand; all others->v3',
              'baseline': baseline, 'routed': result,
              'limitations': ['Route proposed after repeatedly inspected public diagnostic results; not new independent validation.',
                              'This script reconstructs an exact fixed routing counterfactual from saved reports; no actual-video inference.',
                              'Real uploaded-video validation and matching inference semantics remain required before use.'],
              'sources_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [base_path, hand_path]}}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['pendulum', 'pendulum_excluding_suspect_sources', 'other',
          'other_restricted_to_experiment', 'steps', 'paired_scores']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
