"""Append-only BUS-BRA 45-entry protocol; no historical IDs can be executed."""
import csv
from scripts.kaggle.extension417 import ROOT, METRICS, plan as legacy_plan, read, sha
MODELS=('unet','unetpp','attention_unet','resunetpp','pranet','acsnet','hardnet_mseg','caranet','hsnet','cfanet','polyp_pvt','linknet','afdseg','transunet','dapr_unet')
SEEDS=(42,1337,2024)
MANIFEST=ROOT/'BT_UNET_PLAN_AUTO_456.csv'
# Spread heavy external models across independent sessions; complete model groups stay together.
SESSIONS={1:('unet','unetpp','attention_unet','pranet','caranet','cfanet','afdseg','dapr_unet'),
          2:('resunetpp','acsnet','hardnet_mseg','hsnet','polyp_pvt','linknet','transunet')}
def new_rows():
    return [dict(experiment_number=str(418+3*i+j),id=f'auto456__bus_bra__{m}__s{s}',
        type='standard',group='busbra_main',dataset='bus_bra',model=m,variant='hermitian' if m=='dapr_unet' else '',
        seed=str(s),epochs='50',image_size='352',batch_size='6',needs_extra_sources='False')
        for i,m in enumerate(MODELS) for j,s in enumerate(SEEDS)]
def plan():
    old=legacy_plan(); rows=read(MANIFEST)
    if rows != old+new_rows() or len(rows)!=456: raise ValueError('AUTO456 manifest differs from immutable AUTO411 + BUS-BRA extension')
    return rows
def selected(session):
    if session not in SESSIONS: raise ValueError('session must be 1 or 2')
    return [r for r in plan()[411:] if r['model'] in SESSIONS[session]]
if __name__=='__main__':
    old=legacy_plan()
    with MANIFEST.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(old[0]));w.writeheader();w.writerows(old+new_rows())
    assert len(plan())==456
