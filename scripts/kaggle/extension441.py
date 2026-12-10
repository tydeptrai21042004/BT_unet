"""Append-only AUTO-441: identical twelve-baseline roster on all nine datasets."""
from copy import deepcopy
from scripts.kaggle.extension300 import SEEDS

BASELINES = ('unet','unetpp','attention_unet','resunetpp','pranet','acsnet',
             'hardnet_mseg','caranet','hsnet','cfanet','polyp_pvt','linknet')
BUDGETS = {'kvasir_seg':100,'hyper_kvasir_seg':30,'kvasir_instrument':50,
           'isbi2012':50,'bus_uclm':50,'cvc_clinicdb':100,'cvc_colondb':50,
           'etis':50,'isic2018':30}

def main_run(job):
    return (job['dataset'] in BUDGETS and job['model'] in (*BASELINES,'dapr_unet')
            and job['epochs']==BUDGETS[job['dataset']]
            and (job['type']=='standard' or (job['type']=='revision' and job['group']=='convergence')))

def extend_jobs(previous):
    if len(previous)!=324: raise ValueError('AUTO-441 requires exact AUTO-324 prefix')
    jobs=deepcopy(previous)
    have={(j['dataset'],j['model'],j['seed']) for j in jobs if main_run(j)}
    # Keep the previously distributed AUTO-477 prefix IDs (325--441) stable.
    for dataset,epochs in BUDGETS.items():
        for model in BASELINES:
            for seed in SEEDS:
                if (dataset,model,seed) in have: continue
                jobs.append(dict(id=f'extension477__unified_baselines__{dataset}__{model}__s{seed}',
                    type='standard',group='unified_baselines',dataset=dataset,model=model,variant='',
                    config=f'configs/fair/{model}.yaml',seed=seed,epochs=epochs,image_size=352,batch_size=6,num_workers=4))
    assert len(jobs)==441
    keys=[(j['dataset'],j['model'],j['seed']) for j in jobs if main_run(j)]
    assert len(keys)==len(set(keys))==9*13*3
    assert set(keys)=={(d,m,s) for d in BUDGETS for m in (*BASELINES,'dapr_unet') for s in SEEDS}
    return jobs
