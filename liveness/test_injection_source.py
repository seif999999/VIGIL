"""Injection verification without cameras, microphones or robots."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from injection_source import FileCapture
from research_e2e_perf import LatestFrameReader
from research_recording import RecordingFrameReader
from session_camera import camera_mode, is_robot_camera, open_session_camera
from session_research_log import INJECTION_TYPES, validate_attack_type
from evaluate_sessions import compute_condition_metrics, metrics_to_csv_rows, print_condition_table


class Clock:
    def __init__(self): self.t=10.0
    def __call__(self): return self.t
    def sleep(self,seconds): self.t+=seconds


class FileSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.frames=self.root/'frames';self.frames.mkdir()
        for name,level in (('000002.jpg',160),('000000.jpg',40),('000001.jpeg',100)):
            self.assertTrue(cv2.imwrite(str(self.frames/name),np.full((24,32,3),level,np.uint8)))
        self.clock=Clock()
    def source(self,path=None,**kw):
        cap=FileCapture(path or self.frames,clock=self.clock,sleep=self.clock.sleep,**kw)
        self.addCleanup(cap.release);return cap
    def timing(self,values):
        with (self.root/'frames.csv').open('w',newline='') as fh:
            w=csv.writer(fh);w.writerow(('frame_idx','perf_t'));w.writerows(enumerate(values))
    def video(self):
        path=self.root/'test.avi'
        w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10,(32,24))
        self.assertTrue(w.isOpened())
        for level in (40,100,160):w.write(np.full((24,32,3),level,np.uint8))
        w.release();return path
    def test_folder_sorted_fallback_15fps(self):
        cap=self.source();times=[];levels=[]
        for _ in range(3):
            ok,frame=cap.read();self.assertTrue(ok);times.append(self.clock());levels.append(round(frame.mean()))
        self.assertEqual(levels,[40,100,160]);np.testing.assert_allclose(np.diff(times),[1/15,1/15])
        self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),3)
        self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_WIDTH),32)
        self.assertFalse(cap.set(cv2.CAP_PROP_FPS,1000))
    def test_csv_timing_preserves_gaps(self):
        self.timing([900,900.2,900.9]);cap=self.source();times=[]
        for _ in range(3):cap.read();times.append(self.clock())
        np.testing.assert_allclose(np.diff(times),[.2,.7])
    def test_dropped_recorded_frames_preserve_gap(self):
        self.timing([900,900.2,900.9]);(self.frames/'000001.jpeg').unlink()
        cap=self.source();cap.read();cap.read();self.assertAlmostEqual(self.clock(),10.9)
    def test_invalid_timing_rejected(self):
        self.timing([3,2,1])
        with self.assertRaises(ValueError):self.source()
    def test_eof_hold_then_closed(self):
        cap=self.source()
        for _ in range(3):cap.read()
        last=self.clock();self.assertEqual(cap.read(),(False,None))
        self.assertAlmostEqual(self.clock()-last,2+1/15)
        self.assertTrue(cap.end_of_stream);self.assertFalse(cap.isOpened())
        cap.read();self.assertAlmostEqual(self.clock()-last,2+1/15)
    def test_folder_loop_uses_source_rate(self):
        cap=self.source(loop=True)
        self.assertEqual([round(cap.read()[1].mean()) for _ in range(7)],[40,100,160,40,100,160,40])
        self.assertAlmostEqual(self.clock(),10+6/15);self.assertFalse(cap.end_of_stream)
    def test_no_catchup_burst_after_slow_consumer(self):
        cap=self.source();cap.read();self.clock.sleep(5);cap.read();t=self.clock();cap.read()
        self.assertGreaterEqual(self.clock()-t,1/15-1e-9)
    def test_release_and_stop(self):
        stop=threading.Event();cap=self.source(stop_event=stop);cap.read();stop.set()
        self.assertEqual(cap.read(),(False,None));self.assertFalse(cap.isOpened());cap.release();cap.release()
    def test_missing_empty_and_corrupt(self):
        with self.assertRaises(ValueError):self.source(self.root/'missing.mp4')
        empty=self.root/'empty';empty.mkdir()
        with self.assertRaises(ValueError):self.source(empty)
        (self.frames/'000000.jpg').write_bytes(b'broken');cap=self.source()
        self.assertFalse(cap.read()[0]);self.assertTrue(cap.end_of_stream)
    def test_video_fps_and_eof(self):
        cap=self.source(self.video());self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),10)
        for _ in range(3):self.assertTrue(cap.read()[0])
        self.assertAlmostEqual(self.clock(),10.2);self.assertFalse(cap.read()[0]);self.assertAlmostEqual(self.clock(),12.3)
    def test_video_loop_rewinds(self):
        cap=self.source(self.video(),loop=True)
        for _ in range(7):self.assertTrue(cap.read()[0])
        self.assertAlmostEqual(self.clock(),10.6)
    def test_readers_propagate_eof(self):
        class Observer:
            def frame(self,frame):pass
        for cls in (LatestFrameReader,RecordingFrameReader):
            cap=self.source();reader=cls(cap,**({'observer':Observer()} if cls is RecordingFrameReader else {}))
            self.addCleanup(reader.release);reader._thread.join(timeout=1)
            self.assertFalse(reader._thread.is_alive());self.assertFalse(reader.read()[0])
            self.assertFalse(reader.wait_for_new_frame(999,timeout_s=.05)[0]);self.assertTrue(reader.end_of_stream)
    def test_runner_eof_writes_exactly_one_incomplete_row(self):
        import json
        import live_research_e2e_auth as runner
        from live_runtime import InterruptFlag
        cap=self.source()
        while cap.read()[0]:pass
        args=runner.build_arg_parser().parse_args([
            '--camera',f'file:{self.frames}','--mode','passive','--no-tts',
            '--no-console-handler','--max-attempts','1','--label','SCREEN',
            '--attack-type','inject_deepfake','--attempt-log-dir',str(self.root/'logs')])
        with contextlib.ExitStack() as stack:
            for name in ('create_scrfd_detector','FriendAuthPipeline','prewarm_tts',
                         'destroy_opencv_windows'):
                stack.enter_context(patch.object(runner,name))
            stack.enter_context(patch.object(runner,'load_live_enrollments',return_value={'identities':{}}))
            stack.enter_context(patch.object(runner,'_open_camera',return_value=cap))
            stack.enter_context(patch.object(runner.cv2,'namedWindow'))
            stack.enter_context(patch('session_shutdown._OPENCV_UI_CLOSED',False))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            args.pad_backend = 'fasnet'  # legacy fake-model runner path
            self.assertEqual(runner.run_session(args,InterruptFlag()),0)
        rows=[json.loads(line) for path in (self.root/'logs').glob('sessions_*.jsonl')
              for line in path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['final_decision'],'INCOMPLETE')
        self.assertEqual(rows[0]['reason'],'input_end_of_stream')
        self.assertEqual(rows[0]['input_source'],f'file:{self.frames}')

    def test_file_route_never_opens_webcam(self):
        with patch('live_friend_auth._open_camera',side_effect=AssertionError('webcam')):
            cap=open_session_camera(SimpleNamespace(camera=f'file:{self.frames}',file_loop=False))
            self.addCleanup(cap.release);self.assertTrue(cap.read()[0])


class InjectionCliAndMetricsTests(unittest.TestCase):
    def test_cli_defaults_modes_and_file_flags(self):
        from live_research_e2e_auth import build_arg_parser
        p=build_arg_parser();a=p.parse_args([]);self.assertEqual(a.camera,0);self.assertFalse(a.file_loop)
        for mode in ('passive','fixed','random','random_voice','voice_only','challenge','active'):
            a=p.parse_args(['--camera','file:C:/folder with spaces/clip.mp4','--file-loop','--mode',mode,
                            '--label','SCREEN','--attack-type','inject_deepfake'])
            self.assertTrue(a.file_loop);self.assertEqual(a.mode,mode)
            self.assertEqual(a.camera,'file:C:/folder with spaces/clip.mp4')
        self.assertEqual(p.parse_args(['--camera','robot']).camera,'robot')
        self.assertEqual(p.parse_args(['--camera','2']).camera,2)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):p.parse_args(['--camera','file:'])
    def test_camera_mode_and_attack_validation(self):
        self.assertFalse(is_robot_camera('file:clip.mp4'));self.assertTrue(is_robot_camera('robot'))
        self.assertEqual(camera_mode('file:clip.mp4'),'file:clip.mp4')
        for k in INJECTION_TYPES:self.assertEqual(validate_attack_type(k),k)
    def test_injection_separation_and_wilson(self):
        def row(k,d):return {'labels':{'attack_type':k},'final_decision':d}
        base=[row('none','ACCEPT'),row('print','DENY'),row('unenrolled','DENY')]
        rows=base+[row(k,d) for k in INJECTION_TYPES for d in ('ACCEPT','DENY','INCOMPLETE')]
        m=compute_condition_metrics(rows);original=compute_condition_metrics(base)
        for key in ('apcer','apcer_max','bpcer','acer','e2e_attack_accept_rate'):self.assertEqual(m[key],original[key])
        for k in INJECTION_TYPES:
            r=m['injection_accept_rate'][k]
            self.assertEqual((r['numerator'],r['denominator'],r['rate']),(1,2,.5))
            self.assertLess(r['ci_lo'],.5);self.assertGreater(r['ci_hi'],.5)
        self.assertEqual(len([r for r in metrics_to_csv_rows('passive',m) if r['metric']=='injection_accept_rate']),4)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):print_condition_table('passive',m)
        self.assertIn('inject_faceswap',out.getvalue())
    def test_empty_denominators_blank(self):
        m=compute_condition_metrics([])
        for r in m['injection_accept_rate'].values():self.assertIsNone(r['rate'])
        rows=[r for r in metrics_to_csv_rows('passive',m) if r['metric']=='injection_accept_rate']
        self.assertTrue(all(r['value']==r['ci_lo']==r['ci_hi']=='' for r in rows))
    def test_jsonl_input_source(self):
        from live_research_e2e_auth import AttemptState
        from session_research_log import SessionResearchLabels,build_session_attempt_record,SESSION_RECORD_KEYS
        r=build_session_attempt_record(AttemptState(input_source='file:clip.mp4'),mode='passive',
            interaction_mode='generic',labels=SessionResearchLabels(attack_type='inject_deepfake'),
            final_decision='INCOMPLETE',reason='input_end_of_stream')
        self.assertEqual(r['input_source'],'file:clip.mp4');self.assertEqual(set(r),set(SESSION_RECORD_KEYS))
    def test_batch_folder_and_command(self):
        from inject_batch import collect_inputs,runner_command
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'b.mp4').touch();(p/'a.mov').touch();(p/'skip.txt').touch()
            self.assertEqual([v.name for v in collect_inputs([p])],['a.mov','b.mp4'])
            a=SimpleNamespace(mode='passive',label='SCREEN',attack_type='inject_deepfake',record_dir=p/'records')
            cmd=runner_command(p/'b.mp4',a,p/'logs');self.assertIn('file:'+str(p/'b.mp4'),cmd)
            self.assertIn('--no-tts',cmd);self.assertIn('--max-attempts',cmd);self.assertNotIn('--robot-ip',cmd)


if __name__=='__main__':unittest.main()
