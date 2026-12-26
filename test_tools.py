import io
import struct
import unittest
from compare import compare
from plan import plan


def stream(*records):
    return io.BufferedReader(io.BytesIO(struct.pack('=i',2)+b''.join(
        struct.pack('=iff',*r) for r in records)))


class TraceTests(unittest.TestCase):
    def test_comparator(self):
        a = (0,1,0)
        self.assertTrue(compare(stream(a,a),stream(a,a),0))
        self.assertFalse(compare(stream(a),stream((1,0,1)),1))
        self.assertFalse(compare(stream(a),stream((0,1,0.5)),0.01))
        self.assertFalse(compare(stream(a,a),stream(a),0))
        self.assertFalse(compare(stream(a),stream((0,1,float('nan'))),1))
        self.assertFalse(compare(stream(),stream(),0))

    def test_non_greedy_budget(self):
        rows=[dict(tensor=f'blk.{i%64}.w{i}',ternary='1',bytes='1',q2_bytes='2')
              for i in range(400)]
        timings={0:(10,1),16:(8,1),17:(8,1),18:(1,2)}
        result=plan(rows,timings,12,'tq1',1)
        self.assertEqual(result['htp_layers'],[16,17])
        self.assertEqual(result['estimated_saving_us'],12)
        self.assertEqual(plan(rows,timings,12,'q2',1)['htp_layers'],[16])
        self.assertEqual(plan(rows,{},12,'tq1',1)['htp_layers'],[])


if __name__=='__main__':
    unittest.main()
