"""Run independent BUS-BRA session subsets. Completed compact evidence survives cleanup."""
import argparse,concurrent.futures,csv,json,math,os,queue,shutil,statistics,sys,threading,time,traceback
from pathlib import Path
from scripts.kaggle.extension456 import ROOT, MANIFEST, MODELS, METRICS, selected, sha, read, plan
from scripts.kaggle.pending417 import command, env_for
from scripts.kaggle.busbra_acquire import prepare,atomic_json,write_csv
from scripts.kaggle.results_export import validate_auto417_summary
PYTHON=sys.executable
AFD='10354fb72c59717da1e520100f0412cf1b14a6f5'
TRANS='02ef0010b36eb8328b5e689eadaf613602edf9b8'
HEAVY={'afdseg','transunet'}
# Prevent two external models using huge recovery files simultaneously in same session.
heavy_lock=threading.Lock()
disk_lock=threading.Lock()

def configuration(row,base,out,batch,sources):
    import yaml
    model=row['model'];path=ROOT/'configs/fair'/('dapr_hermitian.yaml' if model=='dapr_unet' else model+'.yaml')
    cfg=yaml.safe_load(path.read_text())
    cfg['experiment']={'name':'training','output_root':str(out)}
    cfg['data'].update(dataset='bus_bra',root=str(base/'data'),image_size=352,batch_size=batch,num_workers=2)
    cfg['train'].update(epochs=50,t_max=50,seed=int(row['seed']),gradient_accumulation_steps=6//batch,device='cuda:0',mixed_precision=False)
    if model in sources:
        source,commit=sources[model];cfg['model'].update(source_dir=str(source),source_commit=commit,image_size=352,in_channels=3,num_classes=1)
    if model=='dapr_unet' and cfg['model'].get('fourier_hermitian_constraint') is not True:raise ValueError('Proposal must be Hermitian-compatible')
    return cfg

def profile(row,base,out,sources,gpu,deadline):
    import yaml
    config_file=out/'config.yaml';prof=out/'profile.json'
    if config_file.is_file() and prof.is_file():
        cfg=yaml.safe_load(config_file.read_text())
        if cfg!=configuration(row,base,out,int(cfg['data']['batch_size']),sources):raise ValueError('Config changed on resume')
        r=json.loads(prof.read_text())
        if r['status']!='real_gpu_minibatch_ok' or r['physical_batch']!=cfg['data']['batch_size'] or r['model']!=row['model']:raise ValueError('Invalid previous profile')
        return
    for batch in (6,3,2,1):
        cfg=configuration(row,base,out,batch,sources)
        candidate=out/'candidate.yaml';candidate.write_text(yaml.safe_dump(cfg,sort_keys=False))
        log=out/'logs'/f'profile_b{batch}.log';log.unlink(missing_ok=True);prof.unlink(missing_ok=True)
        try:
            command([PYTHON,'-m','scripts.revision.profile_busbra','--config',candidate,'--output',prof],log,deadline,env_for(gpu))
        except RuntimeError as exc:
            if batch!=1 and 'out of memory' in str(exc).lower():continue
            raise
        candidate.replace(config_file);return
    raise RuntimeError('No valid physical batch size')

def completion(out,row,audit):
    p=out/'complete.json'
    if not p.is_file():return False
    r=json.loads(p.read_text())
    if r['row']!=row or r['manifest_sha256']!=sha(MANIFEST) or r['dataset_audit']!=audit or not r['evidence']:raise ValueError('Completion identity mismatch '+row['id'])
    for f,h in r['evidence'].items():
        if not (out/f).is_file() or sha(out/f)!=h:raise ValueError('Missing/altered compact evidence '+f)
    return True

def cases(base):
    from PIL import Image
    split=base/'data/splits/bus_bra'
    pp=base/'data/processed/bus_bra'
    ids=(split/'test.txt').read_text().splitlines()
    # Fixed GT-size quantiles: choose same cases for all architectures, no prediction-based cherry-picking.
    sizes=[]
    for sid in ids:
        with Image.open(pp/'masks_352'/f'{sid}.png') as im:sizes.append((im.histogram()[255],sid))
    sizes.sort();qs=(0,.05,.25,.5,.75,.95,1)
    chosen=list(dict.fromkeys(sizes[round(q*(len(sizes)-1))][1] for q in qs))
    dest=base/'qualitative';dest.mkdir(exist_ok=True)
    for sid in chosen:
        for kind in ('images','masks'):
            name='input' if kind=='images' else 'gt'
            (dest/name).mkdir(exist_ok=True);shutil.copy2(pp/f'{kind}_352'/f'{sid}.png',dest/name/f'{sid}.png')
    atomic_json(dest/'cases.json',{'selection':'fixed ground-truth lesion-size quantiles','ids':chosen})
    return chosen

def run_one(row,base,sources,audit,chosen,gpu,deadline):
    out=base/'experiments'/row['id'];out.mkdir(parents=True,exist_ok=True)
    if completion(out,row,audit):return
    if time.monotonic()>deadline-120:raise TimeoutError('No remaining run budget')
    with disk_lock:
        if shutil.disk_usage(base).free < (9 if row['model'] in HEAVY else 5)*1024**3:raise OSError('Disk guard: not enough space for checkpoint and atomic recovery')
    profile(row,base,out,sources,gpu,deadline)
    ck=out/'training/checkpoints/best.pt';last=ck.with_name('last.pt')
    recovery=out/'recovery.pt';history=out/'training/results/history.csv';env=env_for(gpu)
    # Reserve minutes for evaluation/benchmark when possible; epoch recovery remains if interrupted.
    train_end=deadline-180
    if not (ck.is_file() and last.is_file() and history.is_file() and len(read(history))==50):
        command([PYTHON,'scripts/train_one.py','--model',row['model'],'--dataset','bus_bra',
            '--config',out/'config.yaml','--recovery-path',recovery],out/'logs/train.log',train_end,env)
    if not ck.is_file() or len(read(history))!=50:raise ValueError('No completed 50-epoch training evidence')
    ev=out/'evaluation';cmd=[PYTHON,'scripts/revision/evaluate_revision.py','--checkpoint',ck,'--dataset','bus_bra',
       '--data-root',base/'data','--cluster-map',base/'data/splits/bus_bra/patient_groups.csv',
       '--image-size','352','--batch-size','4','--device','cuda:0','--output-dir',ev]
    if int(row['seed'])==42:cmd+=['--save-predictions']
    command(cmd,out/'logs/eval.log',deadline,env)
    summary=json.loads((ev/'summary.json').read_text())
    result=validate_auto417_summary(int(row['experiment_number']),row,summary)
    testids=(base/'data/splits/bus_bra/test.txt').read_text().splitlines()
    observed=read(ev/'per_image.csv')
    if summary['checkpoint_sha256']!=sha(ck) or sorted(x['sample_id'] for x in observed)!=testids:raise ValueError('Evaluator checkpoint/test membership mismatch')
    # Undefined distance/calibration metrics may legitimately have zero defined cases.
    if any(k not in summary['metrics_mean'] and summary['metrics_defined_count'].get(k)!=0 for k in METRICS):raise ValueError('Missing metric definition or missing defined-count evidence')
    files=[out/'config.yaml',out/'profile.json',history,out/'training/resolved_train_config.yaml',out/'training/training_provenance.json',ev/'summary.json',ev/'per_image.csv']
    if int(row['seed'])==42:
        eff=out/'efficiency.json'
        command([PYTHON,'scripts/revision/benchmark_inference.py','--checkpoint',ck,'--image-size','352','--batch-size','1',
             '--warmup','20','--repetitions','100','--device','cuda:0','--output',eff],out/'logs/efficiency.log',deadline,env)
        e=json.loads(eff.read_text())
        if e['checkpoint_sha256']!=summary['checkpoint_sha256'] or e['batch_size']!=1 or e['image_size']!=352:raise ValueError('Efficiency provenance mismatch')
        files.append(eff)
        pred=out/'qualitative_masks';pred.mkdir(exist_ok=True)
        for sid in chosen:
            dest=pred/f'{sid}.png';shutil.copy2(ev/'masks'/f'{sid}.png',dest);files.append(dest)
    atomic_json(out/'complete.json',{'row':row,'manifest_sha256':sha(MANIFEST),'dataset_audit':audit,'paper_row':result,
         'evidence':{str(f.relative_to(out)):sha(f) for f in files}})
    assert completion(out,row,audit)
    # Compact cleanup AFTER the receipt is durable. No weights/probability maps in result bundle.
    shutil.rmtree(out/'training/checkpoints',ignore_errors=True);recovery.unlink(missing_ok=True)
    for folder in ('masks','probabilities'):shutil.rmtree(ev/folder,ignore_errors=True)

def summarize(base,rows,audit):
    completed=[];eff=[];pending=[]
    for row in rows:
        out=base/'experiments'/row['id']
        if not completion(out,row,audit):pending.append(int(row['experiment_number']));continue
        r=json.loads((out/'complete.json').read_text())['paper_row'];completed.append(r)
        if int(row['seed'])==42:
            e=json.loads((out/'efficiency.json').read_text());o=e['operation_counts']
            eff.append({'model':row['model'],'seed':42,'params_m':e['parameters_total']/1e6,'trainable_params_m':e['parameters_trainable']/1e6,
                'conv_linear_gmacs':o['conv_linear_macs']/1e9,'fft_proxy_units':o['fft_butterfly_complexity_units'],
                'latency_median_ms':e['latency_ms_median_batch'],'latency_p95_ms':e['latency_ms_p95_batch'],'fps':e['fps_images_per_second'],
                'gpu_peak_allocated_mib':e['gpu_peak_allocated_mib'],'gpu_peak_reserved_mib':e['gpu_peak_reserved_mib'],
                'gpu_name':e['gpu_name'],'torch_version':e['pytorch_version'],'checkpoint_sha256':e['checkpoint_sha256']})
    from scripts.kaggle.results_export import COLUMNS
    write_csv(base/'BUS_BRA_RESULTS.csv',completed,COLUMNS)
    fields=['model','seed','params_m','trainable_params_m','conv_linear_gmacs','fft_proxy_units','latency_median_ms','latency_p95_ms','fps','gpu_peak_allocated_mib','gpu_peak_reserved_mib','gpu_name','torch_version','checkpoint_sha256']
    write_csv(base/'BUS_BRA_PANEL_E.csv',eff,fields)
    stats=[]
    for m in MODELS:
        rr=[r for r in completed if r['model']==m]
        if not rr:continue
        s={'model':m,'n_runs':len(rr)}
        for k in METRICS:
            v=[float(r[k]) for r in rr if r[k] not in ('','---',None)]
            s[k+'_n']=len(v);s[k+'_mean']=statistics.mean(v) if v else '';s[k+'_sd']=statistics.stdev(v) if len(v)>1 else ''
        stats.append(s)
    write_csv(base/'BUS_BRA_MEAN_SD.csv',stats,['model','n_runs']+[k+'_'+s for k in METRICS for s in ('n','mean','sd')])
    atomic_json(base/'status.json',{'selected':len(rows),'completed':len(completed),'pending_ids':pending,'efficiency_rows':len(eff),'historical_entries_unchanged':411})
    return pending

def main():
    p=argparse.ArgumentParser();p.add_argument('--session',type=int,choices=[1,2],required=True);p.add_argument('--workdir',type=Path,required=True)
    p.add_argument('--hours',type=float,default=11.0);p.add_argument('--workers',type=int,choices=[1,2],default=2)
    p.add_argument('--plan-only',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--archive',default=os.getenv('BT_BUSBRA_ARCHIVE'))
    a=p.parse_args();rows=selected(a.session);base=a.workdir.resolve();base.mkdir(parents=True,exist_ok=True)
    print('AUTO456 BUS-BRA IDs:',[r['experiment_number'] for r in rows],flush=True)
    if a.plan_only:return 0
    if not .25<=a.hours<=12:raise ValueError('Invalid session hours')
    deadline=time.monotonic()+a.hours*3600-60
    audit=prepare(base,a.archive);atomic_json(base/'dataset_audit.json',audit)
    chosen=cases(base)
    if a.preflight_only:return 0
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Enable Kaggle GPU')
    sources={};blocked={};errors=[]
    from src.models.official.source417 import install
    for name,commit in (('afdseg',AFD),('transunet',TRANS)):
        if any(r['model']==name for r in rows):
            try:sources[name]=install(name,base/'upstream',commit)
            except Exception as exc:blocked[name]=str(exc)
    # Seed 42 first for every model (computational efficiency/qualitative), then remaining seeds.
    jobs=queue.Queue()
    for row in sorted(rows,key=lambda r:((42,1337,2024).index(int(r['seed'])),int(r['experiment_number']))):
        if row['model'] not in blocked:jobs.put(row)
    report_lock=threading.Lock()
    def worker(gpu):
        while time.monotonic()<deadline-180:
            try:r=jobs.get_nowait()
            except queue.Empty:return
            try:
                if r['model'] in HEAVY:
                    with heavy_lock:run_one(r,base,sources,audit,chosen,gpu,deadline)
                else:run_one(r,base,sources,audit,chosen,gpu,deadline)
            except Exception as exc:
                errors.append({'id':r['id'],'error':str(exc)});print('[FAILED]',r['id'],traceback.format_exc(),flush=True)
            finally:
                with report_lock:
                    atomic_json(base/'errors.json',errors);atomic_json(base/'blocked.json',blocked);summarize(base,rows,audit)
                jobs.task_done()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.workers,torch.cuda.device_count())) as pool:list(pool.map(worker,range(min(a.workers,torch.cuda.device_count()))))
    atomic_json(base/'errors.json',errors);atomic_json(base/'blocked.json',blocked);pending=summarize(base,rows,audit)
    return int(bool(pending or blocked))
if __name__=='__main__':raise SystemExit(main())
