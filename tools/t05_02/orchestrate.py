"""One process per allocated MIG UUID. Preview by default; never submits Slurm jobs."""
import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid
from . import stage3c as sc, common as c, checkpoints as ck

# Paired arms in each execution wave, with deterministic seed order.
ORDER=tuple((arm,seed) for seed in (42,123,2026) for arm in ('exact','restart25'))


def schedule(keys,devices,cpus,parallel):
    c.require(1<=parallel<=4,'Parallelism must be 1–4')
    n=min(parallel,len(devices),len(cpus)); c.require(n>0,'No usable resources')
    c.require(len(set(devices))==len(devices) and len(set(cpus))==len(cpus),'Duplicate resource binding')
    return [[{'arm':k[0],'seed':k[1],'mig':devices[i],'cpu':cpus[i]} for i,k in enumerate(keys[offset:offset+n])] for offset in range(0,len(keys),n)]


def command(row,phase,target,authorization):
    mode='smoke' if phase=='resume' else phase
    args=['taskset','-c',str(row['cpu']),sys.executable,'-m','tools.t05_02.stage3c',mode,'--arm',row['arm'],'--seed',str(row['seed']),'--execute']
    if mode!='preflight': args+=['--target',str(target)]
    if mode=='production': args+=['--authorization-sha',authorization]
    return args


def select_jobs(phase,target,registry,*,authorization=None):
    keys=[]
    for k in ORDER:
        if phase=='resume' and k[1]!=42: continue
        child=registry[k]
        latest=ck.journal(child)[0][-1]['epoch']
        if phase=='preflight':
            if (child/'preflight.json').exists(): continue
            c.require(latest==80,'Cannot preflight advanced smoke child')
        elif phase in ('smoke','resume'):
            if latest>=target: continue
            c.require(latest==target-1 and (child/'preflight.json').is_file(),'Smoke prerequisite missing')
        else:
            if latest>=target: continue
            c.require(sc.next_target(latest)==target,'Complete previous production milestone first')
        keys.append(k)
    return keys


def run_wave(rows,phase,target,authorization,logs):
    processes=[]
    try:
        for row in rows:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=row['mig'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            path=logs/f"{row['arm']}-{row['seed']}.log"
            with path.open('xb') as stream:
                p=subprocess.Popen(command(row,phase,target,authorization),cwd=c.REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append((p,row,path))
            print('START',row,'log:',path,flush=True)
        outcomes=[]
        for p,row,path in processes:
            rc=p.wait(); outcomes.append(dict(row,returncode=rc,log=str(path)))
            print('EXIT',row['arm'],row['seed'],rc,flush=True)
        return outcomes
    except BaseException:
        for p,_,_ in processes:
            if p.poll() is None:
                with suppress(ProcessLookupError): os.killpg(p.pid,signal.SIGTERM)
        for p,_,_ in processes:
            try: p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError): os.killpg(p.pid,signal.SIGKILL)
                p.wait()
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['preflight','smoke','resume','production'],required=True); p.add_argument('--parallel',type=int,default=4); p.add_argument('--target',type=int); p.add_argument('--authorization-sha'); p.add_argument('--execute',action='store_true'); a=p.parse_args()
    ident=sc.code_identity()
    if a.phase=='production':
        c.require(a.target in (120,160,200),'Specify approved milestone')
        if a.execute: sc.verify_authorization(a.authorization_sha,ident)
        registry=sc.registered(); target=a.target
    else:
        c.require(a.target is None and a.authorization_sha is None,'Smoke phase has fixed target and no production authorization')
        sc.check_production(pristine=True); registry=sc.smoke_registry(ident); target={'preflight':None,'smoke':81,'resume':82}[a.phase]
    resources=sc.allocation(minimum_seconds=0)
    cpus=sorted(os.sched_getaffinity(0)); devices=resources['migs']
    c.require(len(cpus)>=min(a.parallel,len(devices)) and resources['host_gib']>=8*min(a.parallel,len(devices)),'Insufficient affinity or host memory')
    jobs=select_jobs(a.phase,target,registry,authorization=a.authorization_sha)
    waves=schedule(jobs,devices,cpus,a.parallel)
    print(json.dumps({'status':'EXECUTE' if a.execute else 'PREVIEW_ONLY','phase':a.phase,'target':target,'waves':waves,'allocation':resources},indent=2),flush=True)
    if not a.execute or not waves: return
    root=c.ROOT/'_protocols'/'stage3c-logs'; root.mkdir(exist_ok=True); c.require(not root.is_symlink(),'Unsafe log directory')
    logs=root/f'{a.phase}-{uuid.uuid4().hex}'; logs.mkdir()
    def interrupt(signum,frame): raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM,interrupt)
    results=[]
    for rows in waves:
        outcomes=run_wave(rows,a.phase,target,a.authorization_sha,logs); results.extend(outcomes)
        if any(x['returncode']!=0 for x in outcomes):
            sc.atomic_json(logs/'outcome.json',{'status':'FAILED','runs':results}); raise SystemExit('Worker failed; inspect logs. Further waves not launched.')
    sc.atomic_json(logs/'outcome.json',{'status':'PASS','runs':results}); print('PASS: logs',logs,flush=True)


if __name__=='__main__': main()
