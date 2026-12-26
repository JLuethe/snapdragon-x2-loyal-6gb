"""Summarize a completed long-context run without embedding prompts or host paths."""
import argparse
import collections
import json
from pathlib import Path


def report(folder):
    settings=json.loads((folder/'settings.json').read_text())
    if not settings.get('context'):
        raise ValueError('Expected a context probe')
    batches=[]
    checkpoints=[]
    target_id=None
    last_time=0
    last_pos=0
    with (folder/'0/cpu.log').open() as f:
        for line in f:
            if not line.startswith('LOYAL_CONTEXT '):
                continue
            _,pos,elapsed,probe,rank,target,top=line.split()
            pos=int(pos)
            elapsed=float(elapsed)
            if target_id is None:
                target_id=int(target)
            if int(target)!=target_id or pos!=512*(1+len(batches)) or elapsed<=sum(batches):
                raise ValueError('Nonsequential context records')
            batches.append(elapsed-sum(batches))
            boundary=pos>=2048 and (pos & (pos-1))==0
            if bool(int(probe))!=boundary:
                raise ValueError('Wrong probe position')
            if boundary:
                checkpoints.append(dict(tokens=pos,elapsed_s=elapsed,rank=int(rank),prediction=int(top),
                                        correct=int(top)==target_id,
                                        segment_tok_s=round((pos-last_pos)/(elapsed-last_time),4)))
                last_time=elapsed
                last_pos=pos
    if last_pos!=settings['context'] or len(batches)*512!=last_pos:
        raise ValueError('Incomplete context run')
    samples=pauses=peak_rss=peak_temp=external=0
    start=None
    stopped=0.0
    freqs=collections.Counter()
    with (folder/'0/cpu.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            samples+=1
            peak_rss=max(peak_rss,r['peak_rss_kib'])
            peak_temp=max(peak_temp,max(r['temperatures_c'].values()))
            if r['paused'] and start is None:
                start=r['elapsed_s']
                pauses+=1
            if not r['paused'] and start is not None:
                stopped+=r['elapsed_s']-start
                start=None
            telem=r.get('telemetry',{})
            external+=telem.get('usb_online')==1
            if not r['paused'] and 'policy0_khz' in telem:
                freqs[telem['policy0_khz']]+=1
    return dict(threads=settings['threads'],kv_q8=settings['kv_q8'],target=target_id,
                batches=len(batches),checkpoints=checkpoints,samples=samples,
                peak_rss_kib=peak_rss,peak_c=peak_temp,cooling_pauses=pauses,
                estimated_paused_s=round(stopped,2),external_power_samples=external,
                policy0_active_samples=sum(freqs.values()),policy0_most_common_khz=freqs.most_common(3))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    print(json.dumps(report(parser.parse_args().run),indent=2))
