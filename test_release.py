from pathlib import Path
import io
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
