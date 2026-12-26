"""Dry-run by default. Full-model trials require --execute and an idle machine."""
import argparse
import contextlib
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import signal
import sys
import time

from compare import LIB, ROOT, compare, idle

HERE = Path(__file__).resolve().parent
HTP = HERE / 'build/v81'
MODES = ('cpu', 'pair', 'fwht', 'both', 'q2', 'q2-match', 'htp')


def temperature(base=Path('/sys/class/thermal')):
    sensors = {}
    for path in base.glob('thermal_zone*'):
        try:
            value = int((path/'temp').read_text()) / 1000
            if value > 0:
                sensors[path.name + '/' + (path/'type').read_text().strip()] = value
        except (OSError, ValueError):
            continue
    if not sensors:
        raise RuntimeError('No usable temperature readings')
    return sensors


def telemetry():
    # Battery flow on external power cannot measure total system draw.
    values={}
    for path in Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq'):
        try:
            values[path.parent.name+'_khz']=int(path.read_text())
        except (ValueError,OSError):
            pass
    power=Path('/sys/class/power_supply')
    try:
        values['battery_uw']=int((power/'qcom-battmgr-bat/power_now').read_text())
        values['usb_online']=int((power/'qcom-battmgr-usb/online').read_text())
    except (OSError,ValueError):
        pass
    return values


def guard(limit):
    idle()
    sensors = temperature()
    if max(sensors.values()) >= limit:
        raise RuntimeError(f'Temperature reached {limit} C')
    return sensors


def weights(layers):
    with (ROOT/'tensors.csv').open() as f:
        selected = [r['tensor'] for r in csv.DictReader(f) if r['ternary']=='1'
                    and int(r['tensor'].split('.')[1]) in layers]
    if not selected or len(selected)>400:
        raise ValueError('Empty or invalid tensor selection')
    return selected


def command(mode, args, path):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('GGML_HEXAGON_', 'LOYAL_')) or key in ('LD_PRELOAD','GGML_BACKEND_PATH'):
            del env[key]
    model = ROOT / ('loyal-q2.gguf' if mode in ('q2','q2-match') else 'loyal-6gb.gguf')
    cmd = [ROOT/'trace', model, path, args.prompt, str(args.steps), str(args.threads)]
    libs = [str(LIB)]
    selected = []
    if mode in ('pair','fwht','both','q2-match'):
        libs.insert(0,str(ROOT/'experimental'))
        env.update(LOYAL_Q2_MATCH=str(int(mode=='q2-match')),LOYAL_PAIR=str(int(mode in ('pair','both'))),
                   LOYAL_FWHT=str(int(mode in ('fwht','both'))))
    if mode in ('htp','replay'):
        if mode=='replay':
            cmd=[HERE/'build/replay',HERE/'build/rows.bin',HTP/'libggml-loyal.so']
            selected=['sample_5120','sample_6144','sample_17408']
        else:
            selected = weights(args.layers)
            cmd.extend([HTP/'libggml-loyal.so','^('+'|'.join(map(re.escape,selected))+')$'])
        libs.append(os.getenv('FASTRPC_LIB',str(Path.home()/'local-ai/qwen4-cpu/accel-research/fastrpc-src/src/.libs')))
        env.update(ADSP_LIBRARY_PATH=str(HTP)+';'+os.getenv('ADSP_LIBRARY_PATH',''),
                   GGML_HEXAGON_DEVICES='1',GGML_HEXAGON_HOSTBUF='0',GGML_HEXAGON_VMEM='1800M',
                   GGML_HEXAGON_MBUF=',300M',GGML_HEXAGON_DMA64='0',GGML_HEXAGON_OPFUSION='0',
                   GGML_HEXAGON_OPLOWER='0',GGML_HEXAGON_PROFILE='1',GGML_HEXAGON_RT_REPACK='0',
                   LOYAL_RESIDENT='1')
    if getattr(args,'context',0):
        env['LOYAL_CONTEXT']=str(args.context)
    if getattr(args,'kv_q8',False):
        env['LOYAL_KV_Q8']='1'
    env['LD_LIBRARY_PATH']=os.pathsep.join(libs)
    return cmd,env,selected


def metrics(log,selected):
    steps = []
    seen = set()
    dsp = []
    for line in log.splitlines():
        if line.startswith('LOYAL_STEP '):
            _,idx,n,wall,cpu=line.split()
            if selected and set(selected)!=seen:
                raise RuntimeError(f'Unexpected DSP placement at step {idx}, missing {set(selected)-seen}, extra {seen-set(selected)}')
            seen.clear()
            steps.append(dict(step=int(idx),tokens=int(n),seconds=float(wall),cpu_seconds=float(cpu)))
        if line.startswith('LOYAL_DSP '):
            _,weight,us,cycles=line.split()
            seen.add(weight)
            dsp.append(dict(step=len(steps),weight=weight,us=int(us),cycles=int(cycles)))
    if not steps:
        raise RuntimeError('No completed model steps')
    if seen:
        raise RuntimeError('DSP records outside measured steps')
    seconds=sum(s['seconds'] for s in steps[1:])
    return dict(steps=steps,prompt_s=steps[0]['seconds'],
                decode_tok_s=(len(steps)-1)/seconds if seconds else None,
                dsp=dsp,dsp_us=sum(d['us'] for d in dsp))


def trial(mode,args,folder):
    trace=folder/(mode+'.bin')
    cmd,env,selected=command(mode,args,trace)
    log=folder/(mode+'.log')
    start=time.monotonic()
    with log.open('w') as output, (folder/(mode+'.jsonl')).open('w') as stream:
        peak=max(guard(args.stop_c).values())
        paused=False
        proc=subprocess.Popen(cmd,env=env,stdout=output,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                temps=guard(args.stop_c)
                peak=max(peak,max(temps.values()))
                elapsed=time.monotonic()-start
                if elapsed>args.timeout:
                    raise TimeoutError(mode)
                if args.context:
                    if not paused and max(temps.values())>=args.stop_c-10:
                        proc.send_signal(signal.SIGSTOP)
                        paused=True
                    elif paused and max(temps.values())<=args.stop_c-18:
                        proc.send_signal(signal.SIGCONT)
                        paused=False
                rss=0
                try:
                    text=Path(f'/proc/{proc.pid}/status').read_text()
                    match=re.search(r'VmHWM:\s+(\d+)',text)
                    if match:
                        rss=int(match[1])
                except FileNotFoundError:
                    pass
                print(json.dumps(dict(elapsed_s=elapsed,paused=paused,peak_rss_kib=rss,temperatures_c=temps,telemetry=telemetry())),
                      file=stream,flush=True)
                time.sleep(0.25 if args.context else 0.5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                if paused:
                    proc.send_signal(signal.SIGCONT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if proc.returncode:
            raise RuntimeError(f'{mode} failed, see {log}')
    text=log.read_text(errors='replace')
    if mode=='replay':
        records=[line.split() for line in text.splitlines() if line.startswith('LOYAL_DSP ')]
        if sorted(r[1] for r in records)!=sorted(selected):
            raise RuntimeError('Expected exactly three DSP replay completions')
        result=dict(parity=True,outputs=800,peak_c=peak,dsp_us=sum(int(r[2]) for r in records),
                    dsp=[dict(weight=r[1],us=int(r[2]),cycles=int(r[3])) for r in records])
        (folder/'replay.json').write_text(json.dumps(result,indent=2))
        return True
    if args.context:
        checkpoints=[]
        for line in text.splitlines():
            if line.startswith('LOYAL_CONTEXT '):
                _,pos,elapsed,probe,rank,target,top=line.split()
                if int(probe):
                    checkpoints.append(dict(tokens=int(pos),seconds=float(elapsed),rank=int(rank),
                                            expected=int(target),prediction=int(top)))
        if not checkpoints or checkpoints[-1]['tokens']!=args.context:
            raise RuntimeError('missing context checkpoint')
        result=dict(checkpoints=checkpoints,peak_c=peak,parity=all(r['expected']==r['prediction'] for r in checkpoints))
        (folder/'cpu.json').write_text(json.dumps(result,indent=2))
        print(checkpoints,flush=True)
        return result['parity']
    result=metrics(text,selected)
    result['peak_c']=peak
    if mode!='cpu':
        with (folder/'cpu.bin').open('rb') as ref,trace.open('rb') as candidate, \
             (folder/(mode+'.comparison')).open('w') as report,contextlib.redirect_stdout(report):
            result['parity']=compare(ref,candidate,args.atol)
    (folder/(mode+'.json')).write_text(json.dumps(result,indent=2))
    return result.get('parity',True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Only run the three small HTP projections')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--layers',type=int,nargs='+',default=[0],choices=range(64))
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--repeat',type=int,default=1)
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--atol',type=float,default=1e-4)
    parser.add_argument('--stop-c',type=float,default=75)
    parser.add_argument('--timeout',type=int,default=600)
    parser.add_argument('--context',type=int,choices=[2048,4096,8192,16384,32768])
    parser.add_argument('--kv-q8',action='store_true')
    args=parser.parse_args()
    if args.context and args.stop_c < 50:
        parser.error("Context cooling requires --stop-c >= 50")
    if args.context and (args.replay or list(args.modes)!=['cpu']):
        parser.error('Context probes require --modes cpu')
    if not (2<=args.steps<=511 and 1<=args.threads<=18 and 0<args.stop_c<=95 and
            0<=args.atol<float('inf') and args.repeat>=1 and args.timeout>0):
        parser.error('Invalid benchmark settings')
    modes=['replay'] if args.replay else list(dict.fromkeys(['cpu',*args.modes]))
    print('Sequential runs:',modes,'HTP layers:',args.layers if 'htp' in modes else [],'current max C:',max(temperature().values()))
    if not args.execute:
        print('Preview only. No model or accelerator opened.')
        return
    guard(args.stop_c)
    required=[ROOT/'trace',ROOT/'loyal-6gb.gguf',LIB/'libllama.so.1']
    if args.replay:
        required=[HERE/'build/replay',HERE/'build/rows.bin',HTP/'libggml-loyal.so',HTP/'libloyal-htp-v81.so']
    if 'htp' in modes:
        required.extend([HTP/'libggml-loyal.so',HTP/'libloyal-htp-v81.so',ROOT/'tensors.csv'])
    if set(modes)&{'q2','q2-match'}:
        required.append(ROOT/'loyal-q2.gguf')
    if set(modes)&{'pair','fwht','both','q2-match'}:
        required.append(ROOT/'experimental/libllama.so.1')
    for file in required:
        if not file.is_file():
            raise SystemExit(f'Missing prerequisite: {file}')
    with (ROOT/'bench.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=ROOT/'benchmarks'/str(time.time_ns())
        out.mkdir(parents=True)
        print(out,flush=True)
        (out/'settings.json').write_text(json.dumps(vars(args),indent=2))
        passed=True
        for i in range(args.repeat):
            folder=out/str(i)
            folder.mkdir()
            for mode in modes:
                print('Running',mode,flush=True)
                passed &= trial(mode,args,folder)
                result=json.loads((folder/(mode+'.json')).read_text())
                summary={k:result[k] for k in ('prompt_s','decode_tok_s','peak_c','dsp_us','outputs') if k in result}
                summary.update(mode=mode,repeat=i,parity=result.get('parity'))
                with (out/'summary.jsonl').open('a') as stream:
                    print(json.dumps(summary),file=stream)
                print(json.dumps(summary),flush=True)
        return 0 if passed else 1


if __name__=='__main__':
    sys.exit(main())
