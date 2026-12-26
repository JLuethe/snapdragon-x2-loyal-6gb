"""Run two sequential CPU decodes. No second model is resident during inference."""
from array import array
import argparse
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT=Path(os.environ.get('LOYAL_HOME',Path.home()/'local-ai/loyal-x2'))
SRC=ROOT/'llama.cpp'
LIB=SRC/'build/bin'

def compare(a,b,tol):
    def read(f):
        raw=f.read(4)
        if len(raw)!=4:
            raise ValueError('truncated trace')
        return struct.unpack('=i',raw)[0]
    size=read(a)
    if size!=read(b) or not 0<size<=1000000:
        raise ValueError('vocabulary mismatch')
    ok=True
    step=0
    while a.peek(1) and b.peek(1):
        x,y=read(a),read(b)
        u,v=array('f'),array('f')
        u.fromfile(a,size)
        v.fromfile(b,size)
        errors=[abs(p-q) for p,q in zip(u,v)]
        peak=max(errors)
        rms=math.sqrt(sum(e*e for e in errors)/size)
        print(f'{step} upstream={x} candidate={y} max_abs={peak:.8g} rms={rms:.8g}')
        if x!=y or not math.isfinite(rms):
            return False
        ok &= peak<=tol
        step+=1
    return ok and step>0 and not a.peek(1) and not b.peek(1)

def idle():
    pattern=r'(^|[ /])(quality\.py|long_v81\.py|phase35\.sh|llama-bench)( |$)'
    if subprocess.run(['pgrep','-u',str(os.getuid()),'-f',pattern],stdout=subprocess.DEVNULL).returncode!=1:
        raise SystemExit('Benchmark running or process check failed. No decode started.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['build','control','pair','fwht','both','q2','q2-match'])
    p.add_argument('--prompt',default='The capital of France is')
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--atol',type=float,default=1e-4)
    a=p.parse_args()
    if not 1<=a.steps<=511 or not 1<=a.threads<=18 or not 0<=a.atol<float('inf'):
        p.error('Invalid steps, threads or tolerance')
    subprocess.run(['c++','-std=c++17','-O2',Path(__file__).with_name('trace.cpp'),
                    '-I'+str(SRC/'include'),'-I'+str(SRC/'ggml/include'),'-L'+str(LIB),
                    '-Wl,-rpath,'+str(LIB),'-lllama','-lggml','-lggml-base','-ldl','-o',ROOT/'trace'],check=True)
    if a.mode=='build':
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        paths=[Path(tmp)/name for name in ('reference','candidate')]
        for i,path in enumerate(paths):
            idle()
            env=os.environ.copy()
            lib=LIB
            env.pop('LD_PRELOAD',None)
            env['LOYAL_Q2_MATCH']=env['LOYAL_PAIR']=env['LOYAL_FWHT']='0'
            model='loyal-6gb.gguf'
            if i and a.mode in ('q2','q2-match'):
                model='loyal-q2.gguf'
            if i and a.mode not in ('control','q2'):
                env['LOYAL_Q2_MATCH']=str(int(a.mode=='q2-match'))
                lib=ROOT/'experimental'
                env['LOYAL_PAIR']=str(int(a.mode in ('pair','both')))
                env['LOYAL_FWHT']=str(int(a.mode in ('fwht','both')))
            if not (lib/'libllama.so.1').is_file() or not (ROOT/model).is_file():
                raise SystemExit('Missing runtime or model')
            env['LD_LIBRARY_PATH']=str(lib)+':'+str(LIB)
            subprocess.run([ROOT/'trace',ROOT/model,path,a.prompt,str(a.steps),str(a.threads)],env=env,check=True)
        with paths[0].open('rb') as a0,paths[1].open('rb') as a1:
            raise SystemExit(0 if compare(a0,a1,a.atol) else 1)

if __name__=='__main__':
    main()
