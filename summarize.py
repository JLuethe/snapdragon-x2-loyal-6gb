"""Extract aggregate statistics from bench.py run directories. No model data is copied."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import sys


def trace_info(path):
    with path.open('rb') as f:
        n, = struct.unpack('=i', f.read(4))
        if not 0 < n <= 1000000 or (path.stat().st_size-4) % (4+4*n):
            raise ValueError('invalid trace')
        tokens = []
        while token := f.read(4):
            tokens.append(str(struct.unpack('=i',token)[0]))
            f.seek(n*4,1)
    with path.open('rb') as f:
        return ' '.join(tokens),hashlib.file_digest(f,'sha256').hexdigest()


def io_cost(log):
    # Exclude startup and teardown. Host copies may also include shared constants.
    steps=log.split('LOYAL_STEP ')[1:-1]
    counts={'map':0,'unmap':0,'upload':0,'download':0}
    copies=maps=0
    for step in steps:
        for kind,size,ns in re.findall(r'LOYAL_IO (\w+) (\d+) (\d+)',step):
            if kind in ('upload','download'):
                counts[kind]+=int(size)
                copies+=int(ns)
            else:
                counts[kind]+=1
                maps+=int(ns)
    return dict(**counts,copy_us=round(copies/1000,3),map_us=round(maps/1000,3))


def rows(folder):
    opts=json.loads((folder/'settings.json').read_text())
    for d in sorted(folder.glob('[0-9]*')):
        for path in sorted(d.glob('*.json')):
            mode=path.stem
            data=json.loads(path.read_text())
            if 'steps' not in data:
                continue
            samples=[json.loads(s) for s in path.with_suffix('.jsonl').read_text().splitlines()]
            tokens,digest=trace_info(path.with_suffix('.bin'))
            diff=path.with_suffix('.comparison')
            errors=re.findall('max_abs=([^ ]+)',diff.read_text()) if diff.exists() else []
            yield dict(threads=opts['threads'],mode=mode,layers=' '.join(map(str,opts['layers'])) if mode=='htp' else '',
                repeat=int(d.name),prompt_tokens=data['steps'][0]['tokens'],prompt_s=data['prompt_s'],
                decode_tok_s=round(data['decode_tok_s'],4) if data['decode_tok_s'] else '',
                peak_rss_kib=max((r['peak_rss_kib'] for r in samples),default=0),peak_c=data['peak_c'],
                passed=data.get('parity',''),max_abs=max(map(float,errors),default=''),
                tokens=tokens,sha256=digest,dsp_decode_us=sum(op['us'] for op in data['dsp'] if op['step']),
                **io_cost(path.with_suffix('.log').read_text(errors='replace')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    writer=None
    for run in args.runs:
        for row in rows(run):
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
