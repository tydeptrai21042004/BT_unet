"""AUTO-402: filter the immutable AUTO-441 queue, then append PH2 only."""
from copy import deepcopy
from scripts.kaggle.extension441 import BASELINES, BUDGETS as OLD_BUDGETS, main_run as old_main_run
from scripts.kaggle.extension300 import SEEDS
EXCLUDED = frozenset({'bus_uclm','isic2018'})
BUDGETS = {d:e for d,e in OLD_BUDGETS.items() if d not in EXCLUDED} | {'ph2':50}

def main_run(job):
    return (job['dataset']=='ph2' and job['model'] in (*BASELINES,'dapr_unet') and int(job['epochs'])==50 and job['type']=='standard') or (job['dataset'] not in EXCLUDED and old_main_run(job))

def revise_jobs(previous):
    if len(previous)!=441: raise ValueError('AUTO-402 requires immutable AUTO-441')
    jobs=deepcopy([j for j in previous if not (set([j['dataset'],*j.get('sources',[]),*j.get('targets',[])]) & EXCLUDED)])
    assert len(jobs)==363
    for model in (*BASELINES,'dapr_unet'):
        for seed in SEEDS:
            job=dict(id=f'extension402__ph2__{model}__s{seed}',type='standard',group='unified_baselines',dataset='ph2',model=model,variant='',config=f'configs/fair/{model}.yaml',seed=seed,epochs=50,image_size=352,batch_size=6,num_workers=4)
            if model=='dapr_unet':
                job['id']='h2__'+job['id']; job['fourier_hermitian_constraint']=True
            jobs.append(job)
    keys=[(j['dataset'],j['model'],j['seed']) for j in jobs if main_run(j)]
    assert len(jobs)==402 and len({j['id'] for j in jobs})==402
    assert len(keys)==len(set(keys))==312 and set(keys)=={(d,m,s) for d in BUDGETS for m in (*BASELINES,'dapr_unet') for s in SEEDS}
    return jobs
