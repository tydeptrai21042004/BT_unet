import csv, json
from pathlib import Path
from scripts.kaggle.metric_policy import (CORE_DATASETS, EXTENDED_DATASETS, required_metrics,
    write_policy_reports, recover_summary_metrics, is_main, finite)
from scripts.kaggle.results_export import MAIN, EXTRA
from scripts.kaggle.fill_metric_tables import fill
ROOT=Path(__file__).resolve().parents[1]

def plan():
    with (ROOT/'BT_UNET_PLAN_AUTO_441.csv').open(newline='') as f: return list(csv.DictReader(f))

def rows(p):
    return [dict(experiment_number=i,experiment_id=s['id'],status='pending',**{k:s[k] for k in ('dataset','model','variant','seed','epochs')},**{k:'---' for k in MAIN+EXTRA}) for i,s in enumerate(p,1)]

def test_fixed_dataset_roster_and_metric_policy(tmp_path):
    p=plan(); r=rows(p)
    for d in CORE_DATASETS+EXTENDED_DATASETS:
        assert sum(s['dataset']==d and is_main(s) for s in p)==39
        assert len(required_metrics(d))==(6 if d in CORE_DATASETS else 24)
    for row in r:
        if row['dataset'] in ('etis','kvasir_seg'):
            row.update(status='complete',**{k:'0.123456' for k in MAIN})
    c,a=write_policy_reports(tmp_path,p,r)
    assert len(a)==39 and all(x['dataset']=='etis' for x in a)
    assert next(x for x in c if x['dataset']=='kvasir_seg')['all_required_numeric']==39
    assert next(x for x in c if x['dataset']=='etis')['completed_with_unavailable_or_undefined']==39
    for d in CORE_DATASETS+EXTENDED_DATASETS:
        with (tmp_path/f'BT_UNET_DATASET_{d}.csv').open() as f:
            reader=csv.DictReader(f); assert len(list(reader))==39
            assert all((m in reader.fieldnames)==(m in required_metrics(d)) for m in MAIN+EXTRA)

def test_same_evaluation_only_blank_cells():
    p=next(s for s in plan() if s['dataset']=='etis')
    row={k:'0.500000' for k in MAIN}; row['boundary_f1']='0.111111'; row['mcc']='---'
    ev={'checkpoint_sha256':'a'*64,'test_sample_count':5}
    summary=dict(dataset=p['dataset'],model=p['model'],training_seed=int(p['seed']),split='test',corruption='clean',removed_frequency_band='none',threshold=.5,input_resolution=352,boundary_tolerance_pixels=2,checkpoint_sha256='a'*64,num_samples=5,metric_protocol_extended='macro per-image, surface dice tolerance equals boundary tolerance; AP is tie-aware; MCC undefined when denominator zero; foreground prediction ECE bins only p>=0.5',metrics_mean={**{k:.5 for k in MAIN},'boundary_f1':.9,'mcc':.6,'hd95_pixels':None})
    assert recover_summary_metrics(row,dict(summary,checkpoint_sha256='b'*64),ev,p)==[]
    assert recover_summary_metrics(row,dict(summary,threshold=.7),ev,p)==[]
    assert recover_summary_metrics(row,summary,ev,p)==['mcc']
    assert row['boundary_f1']=='0.111111' and row['mcc']=='0.600000' and 'hd95_pixels' not in row


def test_tex_fill_preserves_existing_and_blocks_conflicts():
    p=plan(); r=rows(p)
    ext=[i for i,s in enumerate(p,1) if s['dataset'] in EXTENDED_DATASETS and is_main(s)]
    def panel(label,numbers,prefix,metrics):
        return '\\label{tab:'+label+'}\n'+'\n'.join(' & '.join([str(i)]+['label']*(prefix-1)+(['0.500000']+['']*(len(metrics)-1) if i==ext[0] and prefix==5 else ['']*len(metrics)))+' \\\\' for i in numbers)+'\n\\end{longtable}\n'
    from scripts.kaggle.fill_metric_tables import PANELS
    src=''.join(panel(label,range(1,442) if prefix==5 else ext,prefix,metrics) for label,prefix,metrics in PANELS)
    n=ext[0];r[n-1].update(status='complete',**{k:'0.700000' for k in MAIN+EXTRA})
    out,count,conflicts=fill(src,r,p);assert count==0 and conflicts==[n] and out==src
    r[n-1]['dice']='0.500000'
    out,count,conflicts=fill(src,r,p);assert count==23 and conflicts==[] and '0.500000' in out


def test_archive_summary_backfill_and_duplicate_does_not_erase(tmp_path):
    import zipfile
    from scripts.kaggle.reuse_completed import read_archives
    p=plan(); i=next(i for i,s in enumerate(p,1) if s['dataset']=='etis' and is_main(s)); spec=p[i-1]
    row=rows(p)[i-1]; row.update(status='complete',**{k:'0.500000' for k in MAIN})
    row['boundary_f1']='0.111111'
    ev={'experiment':{'id':spec['id']},'checkpoint_sha256':'a'*64,'test_sample_count':5,'test_split':'test'}
    summary=dict(dataset=spec['dataset'],model=spec['model'],training_seed=int(spec['seed']),split='test',corruption='clean',removed_frequency_band='none',threshold=.5,input_resolution=352,boundary_tolerance_pixels=2,checkpoint_sha256='a'*64,num_samples=5,metric_protocol_extended='macro per-image, surface dice tolerance equals boundary tolerance; AP is tie-aware; MCC undefined when denominator zero; foreground prediction ECE bins only p>=0.5',metrics_mean={**{k:.5 for k in MAIN},'boundary_f1':.111111,'mcc':.6})
    for tag,include_summary in [('a',True),('b',False)]:
        with zipfile.ZipFile(tmp_path/f'BT_UNET_SESSION_AUTO_{tag}.zip','w') as z:
            prefix=f'completed_jobs/{i:04d}/'
            z.writestr('session_bundle_manifest.json',json.dumps({'scope':'AUTO','completed_experiment_numbers':[i],'archives':[{'name':f'{i:04d}','format':'compact_metrics'}]}))
            z.write(ROOT/'BT_UNET_PLAN_AUTO_441.csv','BT_UNET_PLAN_AUTO.csv')
            z.writestr(prefix+'paper_row.json',json.dumps(row));z.writestr(prefix+'provenance.json',json.dumps(ev))
            if include_summary:z.writestr(prefix+'evaluations/etis/summary.json',json.dumps(summary))
    actual=read_archives(tmp_path,p)
    assert actual[i][0]['mcc']=='0.600000' and actual[i][0]['boundary_f1']=='0.111111'
    assert actual[i][1]['recovered_from_summary']==['mcc']
