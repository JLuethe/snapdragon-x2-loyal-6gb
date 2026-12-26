from pathlib import Path
import io
import json
import context_report
import tempfile
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bench
import summarize


class ReleaseTests(unittest.TestCase):
    def test_io_is_decode_only(self):
        log = """LOYAL_IO upload 999 888
LOYAL_STEP 0 5 1 1
LOYAL_IO upload 16 100
LOYAL_IO download 32 120
LOYAL_IO map 999 1000
LOYAL_IO unmap 999 250
LOYAL_STEP 1 1 1 1
LOYAL_IO unmap 123 500"""
        self.assertEqual(summarize.io_cost(log),
                         dict(upload=16, download=32, copy_us=0.22, map=1, unmap=1, map_us=1.25))

    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'trace'
            f.write_bytes(struct.pack('=iiffiff',2,0,1,0,1,0,1))
            self.assertEqual(summarize.trace_info(f)[0],'0 1')
            f.write_bytes(f.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                summarize.trace_info(f)

    def test_context_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'0').mkdir()
            settings=dict(context=2048,threads=6,kv_q8=True)
            (folder/'settings.json').write_text(json.dumps(settings))
            log=folder/'0/cpu.log'
            log.write_text(''.join(f'LOYAL_CONTEXT {512*i} {10*i} {int(i==4)} 2 42 43\n'
                                   for i in range(1,5)))
            samples=[dict(elapsed_s=i,peak_rss_kib=7000,temperatures_c={'cpu':66},paused=i==1,
                          telemetry={'policy0_khz':1000,'usb_online':1}) for i in range(3)]
            (folder/'0/cpu.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in samples))
            report=context_report.report(folder)
            self.assertEqual(report['estimated_paused_s'],1)
            self.assertFalse(report['checkpoints'][0]['correct'])
            self.assertEqual(report['checkpoints'][0]['segment_tok_s'],51.2)
            log.write_text(log.read_text().splitlines()[0]+'\n')
            with self.assertRaises(ValueError):
                context_report.report(folder)

    def test_context_cools_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(context=2048,kv_q8=True,threads=6,steps=2,prompt='x',timeout=10,stop_c=85)
            with patch('bench.guard',side_effect=[{'cpu':45},{'cpu':76},{'cpu':62}]), \
                 patch('bench.telemetry',return_value={}),patch('time.sleep'), \
                 patch('subprocess.Popen') as launch, patch('sys.stdout',new=io.StringIO()):
                def run(cmd,env,stdout,stderr):
                    self.assertEqual(env['LOYAL_KV_Q8'],'1')
                    self.assertEqual(env['LOYAL_CONTEXT'],'2048')
                    stdout.write('LOYAL_CONTEXT 2048 60 1 1 42 42\n')
                    return launch.return_value
                launch.side_effect=run
                proc=launch.return_value
                proc.poll.side_effect=[None,None,0,0]
                proc.returncode=0
                self.assertTrue(bench.trial('cpu',args,Path(tmp)))
                self.assertEqual([c.args[0] for c in proc.send_signal.call_args_list],
                                 [bench.signal.SIGSTOP,bench.signal.SIGCONT])


if __name__=='__main__':
    unittest.main()
