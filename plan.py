"""Budgeted placement of dense projections. Missing measurements stay on CPU."""
import argparse
import csv
import json
import os
from pathlib import Path

def plan(rows, measurements, budget, mode, crossing):
    groups = {}
    for row in rows:
        if row['ternary']=='1':
            layer = int(row['tensor'].split('.')[1])
            groups.setdefault(layer, []).append(row)
    if set(groups)!=set(range(64)) or sum(map(len,groups.values()))!=400:
        raise ValueError('Expected 400 dense projections in 64 layers')
    # 0/1 knapsack, exact bytes. Pareto prune after each layer.
    frontier = {0:(0.,[])}
    sizes = {}
    for layer, group in sorted(groups.items()):
        size = sum(int(r['bytes' if mode=='tq1' else 'q2_bytes']) for r in group)
        sizes[layer]=size
        if layer not in measurements:
            continue
        cpu,htp = measurements[layer]
        saving = cpu-htp-crossing
        if saving<=0:
            continue
        candidates=frontier.copy()
        for used,(gain,layers) in frontier.items():
            new=used+size
            if new<=budget and gain+saving>candidates.get(new,(-1,))[0]:
                candidates[new]=(gain+saving,layers+[layer])
        best=-1
        frontier={}
        for used,item in sorted(candidates.items()):
            if item[0]>best:
                frontier[used]=item
                best=item[0]
    used,(gain,selected)=max(frontier.items(),key=lambda p:p[1][0])
    return dict(format=mode,budget_bytes=budget,resident_bytes=used,estimated_saving_us=gain,
                htp_layers=selected,cpu_layers=sorted(set(groups)-set(selected)),
                unmeasured=sorted(set(groups)-set(measurements)),
                htp_weights=[r['tensor'] for k in selected for r in groups[k]],
                bytes_by_layer=sizes)

if __name__=='__main__':
    root=Path(os.environ.get('LOYAL_HOME',Path.home()/'local-ai/loyal-x2'))
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=root/'tensors.csv')
    p.add_argument('--timings',type=Path)
    p.add_argument('--format',choices=['tq1','q2'],default='tq1')
    p.add_argument('--budget-mib',type=int,default=1536)
    p.add_argument('--overhead-us',type=float,default=0)
    a=p.parse_args()
    if a.budget_mib<0 or not 0<=a.overhead_us<float('inf'):
        p.error('Invalid budget or overhead')
    timings={}
    if a.timings:
        with a.timings.open() as f:
            for r in csv.DictReader(f):
                idx=int(r['layer'])
                pair=float(r['cpu_us']),float(r['htp_us'])
                if r['format']!=a.format or idx not in range(64) or idx in timings or not all(0<v<float('inf') for v in pair):
                    p.error('Invalid or duplicate timing')
                timings[idx]=pair
    with a.manifest.open() as f:
        print(json.dumps(plan(csv.DictReader(f),timings,a.budget_mib<<20,a.format,a.overhead_us),indent=2))
