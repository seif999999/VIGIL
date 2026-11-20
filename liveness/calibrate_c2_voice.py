"""Record or measure the real C2 spike corpus; never edit operating-point config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import c2_spike
from c2_voice import ASSETS, CONFIG


def suggested_separator(genuine, negatives):
    """Only suggest a midpoint when observed held-out ranges do not overlap."""
    good = [float(v) for v in genuine if v is not None]
    bad = [float(v) for v in negatives if v is not None]
    if not good or not bad:
        return {'value': None, 'reason': 'insufficient_data'}
    low, high = min(good), max(bad)
    if low <= high:
        return {'value': None, 'reason': 'observed_ranges_overlap',
                'genuine_min': low, 'negative_max': high}
    return {'value': (low + high) / 2, 'reason': 'midpoint_of_observed_gap',
            'genuine_min': low, 'negative_max': high}


def summarize(result, *, claimed_user):
    rows = result['utterances']
    enrolled = result['enrolled_people_with_5_quality_utterances']
    others = [u for u in enrolled if u != claimed_user]
    if claimed_user not in enrolled or len(others) < 2:
        raise ValueError('insufficient_corpus: claimed user and at least two friends each need five valid distinct enrollment sentences')
    heldout = [r for r in rows if r['role'] == 'challenge']
    for user in [claimed_user, *others]:
        if not any(r['person'] == user and r.get('speaker_vs_claimed') is not None for r in heldout):
            raise ValueError('insufficient_corpus: missing held-out challenge utterance for ' + user)
    genuine = [r['speaker_vs_claimed'] for r in heldout if r['person'] == claimed_user]
    impostors = [r['speaker_vs_claimed'] for r in heldout if r['person'] in others]
    genuine_lips = [r['lip_sync']['score'] for r in heldout if r['person'] in enrolled]
    shifts = [r['score'] for r in result['shift_controls']]
    mismatches = [r['score'] for r in result['mismatch_controls']]
    utterances = [{k: v for k, v in r.items() if k != 'embedding'} for r in rows]
    return {'status': 'OPERATING_POINT_NOT_CALIBRATED', 'claimed_user': claimed_user,
            'other_enrolled_people': others, 'utterances': utterances,
            'speaker_ranges': {'genuine': c2_spike.stats(genuine), 'other_people': c2_spike.stats(impostors)},
            'lip_ranges': {'genuine_aligned': c2_spike.stats(genuine_lips),
                           'shifted_same_utterance': c2_spike.stats(shifts),
                           'shifted_other_utterance': c2_spike.stats(mismatches)},
            'suggested_thresholds': {'speaker_cosine': suggested_separator(genuine, impostors),
                                     'lip_correlation': suggested_separator(genuine_lips, shifts + mismatches),
                                     'challenge_wer': 0.0},
            'current_config_unchanged': {'speaker_cosine': CONFIG.speaker_cosine_min,
                                         'lip_correlation': CONFIG.lip_correlation_min,
                                         'challenge_wer': CONFIG.challenge_wer_max},
            'missingness': {'speaker_genuine': sum(v is None for v in genuine),
                            'speaker_other': sum(v is None for v in impostors),
                            'aligned_lips': sum(v is None for v in genuine_lips),
                            'shifted_lips': sum(v is None for v in shifts + mismatches)},
            'limits': ['Self-labeled local recordings; no substituted or generated people.',
                       'Small development corpus does not establish a calibrated security operating point.',
                       'Lip/RMS correlation is an alignment heuristic, not proof of visible audio origin.',
                       'Shifts are non-circular +/-700 ms and other-utterance +700 ms controls.',
                       'Voice cloning and deepfake video are out of scope; no attack-resistance claim.',
                       'No config or real enrollment gallery was edited.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    record = sub.add_parser('record')
    record.add_argument('--corpus', type=Path, required=True)
    record.add_argument('--people', nargs='+', required=True)
    record.add_argument('--camera', type=int, default=0)
    record.add_argument('--mic', type=int, default=None)
    measure = sub.add_parser('calibrate')
    measure.add_argument('--corpus', type=Path, required=True)
    measure.add_argument('--claimed-user', default='seif')
    measure.add_argument('--assets', type=Path, default=ASSETS)
    measure.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    measure.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'record':
        if len(set(args.people)) < 3 or len(set(args.people)) != len(args.people):
            parser.error('--people requires the claimed user and at least two distinct friends')
        for person in args.people:
            for role in ('enroll', 'challenge'):
                c2_spike.record(SimpleNamespace(out=args.corpus, person=person, role=role,
                                                count=6, camera=args.camera, mic=args.mic))
        return 0
    corpus = args.corpus.resolve()
    if not corpus.is_dir() or not any(corpus.glob('*.json')):
        parser.error('insufficient_corpus: record the claimed user and at least two friends first')
    # Reuse the exact speaker frontend and the operational beam_size=1 ASR.
    c2_spike.analyze(SimpleNamespace(out=corpus, assets=args.assets, device=args.device,
                                    claimed_user=args.claimed_user, beam_size=1))
    result = json.loads((corpus / 'results.json').read_text(encoding='utf-8'))
    try:
        report = summarize(result, claimed_user=args.claimed_user)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'utterances'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
