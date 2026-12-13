"""Run one opt-in digital injection attempt per video, without robot or TTS."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid

from session_research_log import INJECTION_TYPES

MODES = ('passive', 'fixed', 'random', 'random_voice', 'voice_only', 'challenge', 'active')
VIDEO_SUFFIXES = {'.mp4', '.mov', '.avi'}


def collect_inputs(paths):
    result = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path.is_dir():
            result.extend(sorted(p for p in path.iterdir() if p.is_file()
                                 and p.suffix.lower() in VIDEO_SUFFIXES))
        elif path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            result.append(path)
        else:
            raise ValueError(f'Expected video or folder of videos: {path}')
    if not result:
        raise ValueError('No mp4/mov/avi inputs found')
    return list(dict.fromkeys(result))


def runner_command(video, args, log_dir):
    cmd = [sys.executable, '-B', str(Path(__file__).with_name('live_research_e2e_auth.py')),
           '--camera', f'file:{video}', '--mode', args.mode, '--label', args.label,
           '--attack-type', args.attack_type, '--max-attempts', '1', '--no-tts',
           '--attempt-log-dir', str(log_dir)]
    if args.record_dir is not None:
        cmd += ['--record-dir', str(args.record_dir.resolve())]
    for key in ('c2_audio_file', 'c2_audio_dir', 'c2_audio_fallback'):
        value = getattr(args, key, None)
        if value is not None:
            cmd += ['--' + key.replace('_', '-'), str(value.resolve())]
    return cmd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', help='Video paths or directories of videos')
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--label', choices=('SCREEN',), default='SCREEN')
    parser.add_argument('--attack-type', choices=INJECTION_TYPES, required=True)
    parser.add_argument('--attempt-log-dir', type=Path, required=True)
    parser.add_argument('--record-dir', type=Path)
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument('--c2-audio-file', type=Path)
    audio.add_argument('--c2-audio-dir', type=Path)
    parser.add_argument('--c2-audio-fallback', type=Path)
    parser.add_argument('--timeout-s', type=float, default=180,
                        help='Per-process safety deadline including model warm-up (default 180)')
    args = parser.parse_args(argv)
    if args.timeout_s <= 0:
        parser.error('--timeout-s must be positive')
    try:
        inputs = collect_inputs(args.inputs)
    except ValueError as exc:
        parser.error(str(exc))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    root = args.attempt_log_dir.resolve() / ('inject_' + stamp)
    summary, failed = [], False
    for index, video in enumerate(inputs, 1):
        log_dir = root / f'{index:04d}_{video.stem}'
        log_dir.mkdir(parents=True)
        cmd = runner_command(video, args, log_dir)
        print(f'[INJECT] {video} -> {log_dir}', flush=True)
        try:
            with (log_dir / 'runner_output.txt').open('w', encoding='utf-8') as out:
                proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parent,
                                      stdout=out, stderr=subprocess.STDOUT,
                                      timeout=args.timeout_s, check=False)
            code, error = proc.returncode, ''
        except subprocess.TimeoutExpired:
            code, error = -1, 'runner_timeout'
        rows = []
        for path in sorted(log_dir.glob('sessions_*.jsonl')):
            rows.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                        if line.strip())
        if len(rows) == 1:
            row = rows[0]
            decision, reason = row['final_decision'], row['reason']
            if code != 0:
                reason += f' (runner exit {code})'
        else:
            decision, reason = 'ERROR', error or f'runner_exit_{code}; session_rows={len(rows)}'
        failed |= code != 0 or len(rows) != 1
        summary.append((str(video), args.mode, decision, reason))
    print('\nfile | mode | decision | reason')
    for row in summary:
        print(' | '.join(row))
    print(f'Logs: {root}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
