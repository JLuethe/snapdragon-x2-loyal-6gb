import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(layers=[0], prompt='sample', steps=2, threads=1,
                                    stop_c=75, context=None, timeout=20, atol=1e-4)
        (self.root/'tensors.csv').write_text(
            'tensor,ternary\nblk.0.a.weight,1\nblk.0.x,0\nblk.1.b,1\n')

    def test_sensor_policy(self):
        zone = self.root/'thermal_zone1'
        zone.mkdir()
        with self.assertRaises(RuntimeError):
            bench.temperature(self.root)
        (zone/'type').write_text('cpu')
        (zone/'temp').write_text('71000')
        self.assertEqual(bench.temperature(self.root), {'thermal_zone1/cpu':71})
        with patch('bench.idle'), patch('bench.temperature', return_value={'cpu':75}):
            with self.assertRaises(RuntimeError):
                bench.guard(75)

    def test_existing_benchmark_blocks_launch(self):
        with patch('bench.idle', side_effect=SystemExit), patch('subprocess.Popen') as launch:
            with self.assertRaises(SystemExit):
                bench.trial('cpu', self.args, self.root)
            launch.assert_not_called()

    def test_stop_during_run(self):
        with patch('bench.guard', side_effect=[{'cpu':40}, RuntimeError]), patch('subprocess.Popen') as launch:
            launch.return_value.poll.return_value=None
            with self.assertRaises(RuntimeError):
                bench.trial('cpu', self.args, self.root)
            launch.return_value.terminate.assert_called_once()

    def test_reject_fallback(self):
        with self.assertRaises(RuntimeError):
            bench.metrics('LOYAL_STEP 0 5 1 1',['blk.0.a.weight'])

    def test_replay_requires_device_evidence(self):
        def fake(cmd,env,stdout,stderr):
            self.assertEqual(cmd[0].name,'replay')
            self.assertEqual(cmd[1].name,'rows.bin')
            for k in widths:
                stdout.write(f'LOYAL_DSP sample_{k} 8 1500\n')
            return SimpleNamespace(poll=lambda:0,returncode=0)
        with patch('bench.guard',return_value={'soc':51}),patch('subprocess.Popen',fake):
            widths=[5120,6144]
            with self.assertRaises(RuntimeError):
                bench.trial('replay',self.args,self.root)
            widths.append(17408)
            self.assertTrue(bench.trial('replay',self.args,self.root))
        result=json.loads((self.root/'replay.json').read_text())
        self.assertEqual(result['dsp_us'],24)

    def test_matched_activation_mode(self):
        cmd,env,_=bench.command('q2-match',self.args,self.root/'test.bin')
        self.assertEqual(cmd[1].name,'loyal-q2.gguf')
        self.assertEqual(env['LOYAL_Q2_MATCH'],'1')
        self.assertEqual(env['LOYAL_PAIR'],'0')
        self.assertIn('experimental',env['LD_LIBRARY_PATH'])
        _,standard,_=bench.command('q2',self.args,self.root/'test.bin')
        self.assertNotIn('LOYAL_Q2_MATCH',standard)

    def test_mock_trial(self):
        log='LOYAL_STEP 0 5 1.0 0.2\nLOYAL_STEP 1 1 0.125 0.1\n'
        def fake(cmd,env,stdout,stderr):
            Path(cmd[2]).write_bytes(struct.pack('=iiffiff',2,0,1,0,1,0,1))
            if len(cmd)>6:
                self.assertEqual(env['GGML_HEXAGON_DMA64'],'0')
                self.assertEqual(cmd[-1],r'^(blk\.0\.a\.weight)$')
                for step in log.splitlines():
                    stdout.write('LOYAL_DSP blk.0.a.weight 23 41000\n'+step+'\n')
            else:
                stdout.write(log)
            return SimpleNamespace(poll=lambda:0,returncode=0)
        with patch('bench.ROOT',self.root),patch('bench.guard',return_value={'soc':51}),patch('subprocess.Popen',fake):
            for mode in ['cpu','htp']:
                self.assertTrue(bench.trial(mode,self.args,self.root))
        result=json.loads((self.root/'htp.json').read_text())
        self.assertEqual(result['dsp_us'],46)
        self.assertEqual(result['decode_tok_s'],8)


if __name__=='__main__':
    unittest.main()
