"""Offline full-attempt sensitivity study using recorded scores, never a model invocation.

Every PAD window is re-decided; C1/C2 outcomes stay recorded. Missing counterfactual challenges,
changed challenge identity bindings, incomplete evidence and unobserved retry /
recenter paths are UNREPRODUCIBLE, never fabricated ACCEPT/DENY outcomes.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from analyze_fasnet_temporal_aggregation import (
    decide_mean_real, decide_median_real, frame_exclusion_reason,
    min_valid_for_window, _decide_from_real_mass,
)
from research_e2e_decision import (
    E2EDecision, IdentityState, IdentityWindowSummary,
    apply_always_challenge1_route, apply_passive_mode_route,
    apply_pre_c1_hard_deny_post_c1, apply_random_cascade_route, apply_voice_only_route, REASON_PRE_C2_HARD_DENY_C2,
    enforce_same_identity_after_c1, is_unsupported_pose_identity_gap,
    route_after_challenge1, route_after_challenge2, route_after_pad_window,
    summarize_identity, REASON_PRE_C1_HARD_DENY_C1,
)
from research_identity_continuity import ContinuityConfig, assess_facenet_continuity


@dataclass(frozen=True)
class Variant:
    window_s: float = 5.0
    pad_real_min: float = .99
    aggregation: str = 'median'
    l2_match: float = 7.0
    l2_unknown: float = 9.0
    motion_gate: bool = False
    min_face_gate: bool = False
    identity_reducer: str = 'recorded'
    continuity: str = 'on'
    identity_mode: str = 'ternary'
    pad_mode: str = 'ternary'

    @property
    def name(self):
        if self == Variant():
            return 'baseline'
        return (f'w{self.window_s:g}_r{self.pad_real_min:g}_{self.aggregation}'
                f'_l2{self.l2_match:g}_{self.l2_unknown:g}_motion{int(self.motion_gate)}'
                f'_face{int(self.min_face_gate)}_idred{self.identity_reducer}'
                f'_cont{self.continuity}_id{self.identity_mode}_pad{self.pad_mode}')


DEFAULT_GRID = dict(window_s=[1., 2., 3., 4., 5.],
                    pad_real_min=[.80, .85, .90, .95, .98, .99, .995],
                    aggregation=['median'], l2_match=[6.5, 7., 7.5, 8., 9.],
                    l2_unknown=[9.], motion_gate=[False], min_face_gate=[False],
                    identity_reducer=['recorded'], continuity=['on', 'off'],
                    identity_mode=['ternary'], pad_mode=['ternary'])
PRESETS = {'simple_baseline': dict(continuity='off', identity_mode='binary',
                                  pad_mode='binary', identity_reducer='median')}


def variants_from_grid(grid, preset=None):
    if preset is not None and preset not in PRESETS:
        raise ValueError(f'Unknown preset: {preset}')
    if set(grid) - set(DEFAULT_GRID):
        raise ValueError(f'Unknown grid dimensions: {set(grid) - set(DEFAULT_GRID)}')
    dimensions = {key: grid.get(key, [getattr(Variant(), key)]) for key in DEFAULT_GRID}
    for key, value in PRESETS.get(preset, {}).items():
        if key in grid and grid[key] != [value]:
            raise ValueError(f'{preset} requires {key}=[{value!r}]')
        dimensions[key] = [value]
    for key, vals in dimensions.items():
        if not isinstance(vals, list) or not vals:
            raise ValueError(f'{key} must be a nonempty list')
    result = [Variant()]
    for values in itertools.product(*dimensions.values()):
        v = Variant(**dict(zip(dimensions, values)))
        if (not 0 < v.window_s <= 5 or not 0 <= v.pad_real_min <= 1
                or not v.l2_match > 0
                or (v.identity_mode == 'ternary' and not v.l2_match <= v.l2_unknown)
                or v.aggregation not in ('median', 'mean', 'p25')
                or v.identity_reducer not in ('recorded', 'median', 'min')
                or v.continuity not in ('on', 'off')
                or v.identity_mode not in ('ternary', 'binary')
                or v.pad_mode not in ('ternary', 'binary')
                or type(v.motion_gate) is not bool or type(v.min_face_gate) is not bool):
            raise ValueError(f'Invalid variant: {v}')
        if v not in result:
            result.append(v)
    return result


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as src:
        return [json.loads(line) for line in src if line.strip()]


def first_window(rows, t0, duration):
    """Include the first sample at/after the boundary, as FrozenPadWindowBuffer does."""
    result = []
    for row in rows:
        result.append(row)
        if row['perf_t'] - t0 >= duration:
            return result
    return None


def motion_percent(rows):
    """RMS 2D center displacement about its mean / median face width, percent."""
    boxes = [r['bbox'] for r in rows if r.get('bbox') and r['bbox'][2] > 0]
    if not boxes:
        return None
    centers = np.asarray([(x+w/2, y+h/2) for x, y, w, h in boxes])
    sigma = float(np.sqrt(np.var(centers[:, 0]) + np.var(centers[:, 1])))
    return 100 * sigma / float(np.median([b[2] for b in boxes]))


def pad_state(rows, v, thresholds):
    spoof = thresholds.get('spoof_min', .85)
    min_valid = min_valid_for_window(v.window_s)
    if v.window_s == thresholds.get('window_s', 5.):
        min_valid = thresholds.get('min_valid', min_valid)
    func = decide_mean_real if v.aggregation == 'mean' and v.pad_mode == 'ternary' else decide_median_real
    decision = func(rows, v.pad_real_min, spoof, window_s=v.window_s,
                    min_valid=min_valid, exclude_identity_failures=False)
    if v.pad_mode == 'binary':
        if decision.n_valid < min_valid:
            return decision.state
        # SPOOF is the routing rejection token; the recorded SPOOF band is ignored.
        return 'REAL' if decision.median_real >= v.pad_real_min else 'SPOOF'
    if v.aggregation != 'p25' or decision.n_valid < min_valid:
        return decision.state
    usable = [r for r in rows if frame_exclusion_reason(r, exclude_identity_failures=False) is None]
    real = float(np.percentile([r['fasnet_real_score_avg'] for r in usable], 25))
    # Conservatively pair lower REAL quartile with upper SPOOF quartile.
    spoofs = [r['fasnet_spoof_score_combined'] for r in usable
              if r.get('fasnet_spoof_score_combined') is not None]
    spoof_mass = float(np.percentile(spoofs, 75)) if spoofs else None
    return _decide_from_real_mass(real, spoof_mass, v.pad_real_min, spoof)


def identity_summary(rows, v, meta, opening=None):
    opening = opening or {}
    frame_diags = [r['facenet_diag'] for r in rows if r.get('identity_usable') and r.get('facenet_diag')]
    diags = list(opening.get('continuity_prefix', [])) + frame_diags
    # Off means only usable per-frame evidence in this selected window, no history.
    distances = (list(opening.get('identity_prefix', [])) if v.continuity == 'on' else [])
    distances += [(d['l2'], d.get('cand')) for d in frame_diags]
    reducer = (meta['thresholds'].get('identity_window_agg', 'median')
               if v.identity_reducer == 'recorded' else v.identity_reducer)
    summary = summarize_identity(distances,
        threshold=v.l2_match if v.identity_mode == 'binary' else v.l2_unknown,
        confident_threshold=v.l2_match,
        agg_policy=reducer)
    if v.continuity == 'on':
        cfg = ContinuityConfig(**meta['thresholds'].get('continuity', {}))
        continuity = assess_facenet_continuity(diags, window_end_frame_seq=rows[-1]['frame_seq'], config=cfg)
        if summary.state in (IdentityState.MATCH, IdentityState.UNCERTAIN) and not continuity.ok:
            summary = replace(summary, state=IdentityState.UNAVAILABLE, recognized=False)
    tail = rows[-1]
    pose_gap = is_unsupported_pose_identity_gap(n_facenet_ok=summary.n_facenet_ok,
        unsupported_pose_count=tail.get('unsupported_pose_count', 0),
        other_invalid_count=tail.get('other_invalid_count', 0))
    return summary, pose_gap


def route_window(pad, identity, context, mode, expected, hard_deny, *, unsupported_pose=None):
    post = context['post_challenge1']
    route = route_after_pad_window(pad_state=pad, identity=identity, post_challenge1=post,
        invalid_retry_count=context.get('invalid_retry_count', 0),
        unsupported_pose=context.get('unsupported_pose', False) if unsupported_pose is None else unsupported_pose,
        pose_recenter_count=context.get('pose_recenter_count', 0))
    route = enforce_same_identity_after_c1(route, identity=identity,
        expected_identity=expected, post_challenge1=post)
    if mode == 'fixed':
        route = apply_always_challenge1_route(route, post_challenge1=post)
    if mode == 'passive':
        route = apply_passive_mode_route(route)
    before_random = route
    route = apply_random_cascade_route(route, mode=mode, identity=identity,
        expected_identity=expected, post_challenge1=post)
    if route.reason == REASON_PRE_C1_HARD_DENY_C1:
        hard_deny = before_random.reason
    route = apply_pre_c1_hard_deny_post_c1(route, mode=mode, pre_c1_hard_deny_reason=hard_deny)
    if mode == 'voice_only':
        before_voice = route
        route = apply_voice_only_route(route, identity=identity)
        if route.reason == REASON_PRE_C2_HARD_DENY_C2:
            hard_deny = before_voice.reason
    return route, hard_deny


def replay_attempt(meta, frames, events, v, *, motion_max_pct=8., min_face_px=80.):
    """Return (decision, reason); downstream evidence is never synthesized."""
    if not meta.get('complete') or meta.get('dropped_metadata_count'):
        return 'UNREPRODUCIBLE', 'incomplete_recording'
    windows = [e for e in events if e['event'] == 'window_close']
    if not windows:
        return 'UNREPRODUCIBLE', 'no_completed_pad_window'
    expected = None
    hard_deny = None
    route = None
    challenged = False
    for context in windows:
        if context['post_challenge1'] and not challenged:
            return 'UNREPRODUCIBLE', 'unobserved_pre_c1_path'
        rows = [r for r in frames if r.get('window_id') == context['window_id']]
        if len(rows) != context['n_frames']:
            return 'UNREPRODUCIBLE', 'missing_window_evaluations'
        selected = first_window(rows, context['window_id'], v.window_s)
        if not selected:
            return 'UNREPRODUCIBLE', 'incomplete_window_duration'
        motion = motion_percent(selected)
        if v.motion_gate and motion is None:
            return 'UNREPRODUCIBLE', 'missing_motion_evidence'
        if v.motion_gate and motion > motion_max_pct:
            return 'DENY', 'motion_gate'
        widths = [r['face_width_px'] for r in selected if r.get('face_detected')]
        if v.min_face_gate and (not widths or any(w is None for w in widths)):
            return 'UNREPRODUCIBLE', 'missing_face_width'
        if v.min_face_gate and min(widths) < min_face_px:
            return 'DENY', 'min_face_px'
        pad = pad_state(selected, v, meta['thresholds'])
        opening = next((e for e in events if e['event'] == 'window_open'
                        and e['window_id'] == context['window_id']), None)
        identity, pose_gap = identity_summary(selected, v, meta, opening)
        route, hard_deny = route_window(pad, identity, context, meta['mode'], expected,
                                        hard_deny, unsupported_pose=pose_gap)
        if route.decision in (E2EDecision.ACCEPT, E2EDecision.DENY, E2EDecision.CHALLENGE2_UNAVAILABLE):
            return route.decision.value, route.reason
        if route.decision == E2EDecision.CHALLENGE1_REQUIRED:
            # A fixed recorded challenge can only be replayed for its original person.
            expected = identity.best_identity
            c1_events = [e for e in events if e['event'] == 'c1_result']
            if not c1_events:
                if any(e['event'] == 'challenge_issued' for e in events):
                    return 'UNREPRODUCIBLE', 'missing_recorded_c1_result'
                return 'not_evaluable_challenge_not_run', 'missing_recorded_c1'
            if expected != next((e.get('expected_identity') for e in windows if e['post_challenge1']), expected):
                return 'UNREPRODUCIBLE', 'changed_c1_identity_binding'
            c1 = c1_events[0]
            if 'expected_identity' in c1 and expected != c1['expected_identity']:
                return 'UNREPRODUCIBLE', 'changed_c1_identity_binding'
            if c1.get('stale'):
                return 'DENY', 'stale_challenge_response'
            if c1['fail_reason'] == 'CANCELLED':
                return 'DENY', 'challenge1_cancelled'
            after = route_after_challenge1(succeeded_gesture=c1['passed'], fail_reason=c1['fail_reason'])
            if after.decision == E2EDecision.DENY:
                return after.decision.value, after.reason
            challenged = True
        elif route.decision == E2EDecision.CHALLENGE2_REQUIRED:
            c2 = next((e for e in events if e['event'] == 'c2_result'), None)
            issued = next((e for e in events if e['event'] == 'c2_sentence_issued'), None)
            expected = expected if context['post_challenge1'] else identity.best_identity
            if not c2 or not issued:
                if issued or c2:
                    return 'UNREPRODUCIBLE', 'incomplete_recorded_c2'
                return 'not_evaluable_challenge_not_run', 'missing_recorded_c2'
            if expected != issued.get('expected_identity'):
                return 'UNREPRODUCIBLE', 'changed_c2_identity_binding'
            after = route_after_challenge2(passed=c2['passed'], fail_reason=c2['fail_reason'],
                unavailable=c2['fail_reason'] in ('no_voice_enrollment', 'models_unavailable', 'tts_unavailable'))
            # The runner logs unavailable C2 as auth DENY while retaining its phase/status.
            decision = 'DENY' if after.decision == E2EDecision.CHALLENGE2_UNAVAILABLE else after.decision.value
            if meta['mode'] == 'voice_only' and hard_deny and decision != 'DENY':
                return 'DENY', f'pre_c2_hard_deny:{hard_deny}'  # live never overturns it
            return decision, after.reason
        # Do not reuse an unrelated next window if this variant changed sequencing.
        if route.decision in (E2EDecision.RETRY, E2EDecision.PENDING):
            if route.decision.value != context['decision'] or route.reason != context['reason']:
                return 'UNREPRODUCIBLE', 'changed_retry_or_recenter_path'
    # Recenter timeouts / interruptions have no decision-window function.
    return 'UNREPRODUCIBLE', 'missing_downstream_window_or_recenter_outcome'


def wilson(successes, n):
    if not n:
        return None, None
    z = 1.959963984540054
    p = successes/n
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return center-half, center+half


def write_csv(path, rows, fields=None):
    with Path(path).open('x', newline='', encoding='utf-8') as dest:
        writer = csv.DictWriter(dest, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(paths, sessions, variants, *, motion_max_pct=8., min_face_px=80.):
    attempts = []
    groups = defaultdict(list)
    for path in paths:
        meta = json.loads((path/'meta.json').read_text(encoding='utf-8'))
        frames = read_jsonl(path/'per_frame.jsonl')
        events = read_jsonl(path/'events.jsonl')
        session = sessions.get(meta['session_id'])
        if session is None:
            raise ValueError(f"No sessions JSONL row for {meta['session_id']}")
        labels = session.get('labels', meta.get('labels', {}))
        first = next((e for e in events if e['event'] == 'window_close' and not e['post_challenge1']), None)
        motion = motion_percent([r for r in frames if first and r.get('window_id') == first['window_id']])
        row = dict(attempt=meta['session_id'], attempt_id=session.get('attempt_id', ''), mode=meta['mode'],
                   labels=json.dumps(labels, sort_keys=True), condition=labels.get('condition', ''),
                   live_decision=session['final_decision'], live_reason=session['reason'],
                   motion_pct=motion, baseline_check='')
        for v in variants:
            decision, reason = replay_attempt(meta, frames, events, v,
                motion_max_pct=motion_max_pct, min_face_px=min_face_px)
            row[v.name] = f'{decision}|{reason}'
            groups[(v.name, meta['mode'], labels.get('attack_type', 'none'), labels.get('condition', ''))].append(decision)
            if v == Variant():
                if decision not in ('ACCEPT', 'DENY', 'CHALLENGE2_UNAVAILABLE'):
                    check = f'UNREPRODUCIBLE:{reason}'
                else:
                    check = 'MATCH' if (decision, reason) == (session['final_decision'], session['reason']) else 'MISMATCH'
                row['baseline_check'] = check
                if check != 'MATCH':
                    print(f"BASELINE {check} {meta['session_id']}: replay={decision}|{reason}; "
                          f"live={session['final_decision']}|{session['reason']}")
        attempts.append(row)
    summary = []
    for (variant, mode, attack, condition), decisions in groups.items():
        accepted = decisions.count('ACCEPT')
        rejected = sum(d in ('DENY', 'CHALLENGE2_UNAVAILABLE') for d in decisions)
        n_valid = accepted + rejected
        successes = rejected if attack == 'none' else accepted
        low, high = wilson(successes, n_valid)
        summary.append(dict(variant=variant, mode=mode, attack_type=attack, condition=condition,
            N=len(decisions), evaluable_N=n_valid, accepted=accepted, rejected=rejected,
            not_evaluable=len(decisions)-n_valid,
            not_evaluable_challenge_not_run=decisions.count('not_evaluable_challenge_not_run'),
            unreproducible=decisions.count('UNREPRODUCIBLE'),
            acceptance_rate=accepted/n_valid if n_valid else None,
            acceptance_wilson95_low=wilson(accepted, n_valid)[0],
            acceptance_wilson95_high=wilson(accepted, n_valid)[1],
            genuine_rejection_rate=successes/n_valid if n_valid and attack == 'none' else None,
            attack_acceptance_rate=successes/n_valid if n_valid and attack != 'none' else None,
            wilson95_low=low, wilson95_high=high))
    return attempts, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record_dirs', nargs='+', type=Path, help='Attempt directories or parent recording directories')
    parser.add_argument('--sessions', nargs='+', required=True, type=Path)
    parser.add_argument('--grid', type=Path, help='JSON object of dimension -> list; unspecified dimensions use baseline')
    parser.add_argument('--preset', choices=sorted(PRESETS), help='Offline policy preset; baseline is always included')
    parser.add_argument('--output-dir', required=True, type=Path, help='New output directory (never overwrites)')
    parser.add_argument('--motion-max-pct', type=float, default=8.)
    parser.add_argument('--min-face-px', type=float, default=80.)
    parser.add_argument('--rerun-models', action='store_true', help='Reserved TODO: model re-evaluation is not implemented')
    args = parser.parse_args(argv)
    if args.rerun_models:
        parser.error('TODO --rerun-models: requires model/gallery/preprocessing provenance; use logged scores for now')
    if args.motion_max_pct < 0 or args.min_face_px <= 0:
        parser.error('motion-max-pct must be nonnegative and min-face-px positive')
    try:
        grid = json.loads(args.grid.read_text(encoding='utf-8')) if args.grid else dict(DEFAULT_GRID)
        if args.preset and not args.grid:
            grid.update({key: [value] for key, value in PRESETS[args.preset].items()})
        variants = variants_from_grid(grid, args.preset)
        paths = []
        for root in args.record_dirs:
            found = [root] if (root/'meta.json').is_file() else sorted(p.parent for p in root.glob('*/meta.json'))
            if not found:
                raise ValueError(f'No completed recording metadata under {root}')
            paths.extend(found)
        paths = list(dict.fromkeys(p.resolve() for p in paths))
        sessions = {}
        for source in args.sessions:
            for row in read_jsonl(source):
                sid = row['session_id']
                if sid in sessions and sessions[sid] != row:
                    old_inc = sessions[sid].get('final_decision') == 'INCOMPLETE'
                    new_inc = row.get('final_decision') == 'INCOMPLETE'
                    if old_inc and new_inc:
                        continue  # reset attempt flushed twice: keep first row
                    if old_inc != new_inc:
                        if old_inc:
                            sessions[sid] = row  # keep the decided row
                        continue
                    raise ValueError(f'Conflicting session rows for {sid}')
                sessions[sid] = row
        attempts, summary = evaluate(paths, sessions, variants,
            motion_max_pct=args.motion_max_pct, min_face_px=args.min_face_px)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_csv(args.output_dir/'attempts.csv', attempts)
        write_csv(args.output_dir/'summary.csv', summary)
        print('variant | mode | attack_type | condition | N | accepted | rejected | not_evaluable | rate | Wilson95')
        for row in summary:
            rate = row['genuine_rejection_rate'] if row['attack_type'] == 'none' else row['attack_acceptance_rate']
            ci = f"[{row['wilson95_low']:.4f}, {row['wilson95_high']:.4f}]" if rate is not None else 'n/a'
            print(' | '.join(str(row[k]) for k in ('variant','mode','attack_type','condition','N','accepted','rejected','not_evaluable'))
                  + f" | {rate if rate is not None else 'n/a'} | {ci}")
        checks = [a['baseline_check'] for a in attempts]
        print(f"Baseline: {checks.count('MATCH')} matched, {checks.count('MISMATCH')} mismatched, "
              f"{sum(c.startswith('UNREPRODUCIBLE') for c in checks)} unreproducible")
        return 1 if any(c != 'MATCH' for c in checks) else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
