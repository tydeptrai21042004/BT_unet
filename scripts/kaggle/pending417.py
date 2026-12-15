"""AUTO417 manifest-aware scheduler using the native registry, trainer and evaluator."""
import argparse, concurrent.futures, csv, hashlib, json, math, os, shutil, signal, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from scripts.kaggle.extension417 import ROOT, METRICS, plan, select, sha, read, DEFAULT_RANGES

from scripts.kaggle.results_export import write_evidence_json as write_json, validate_auto417_summary, _write_csv, COLUMNS

def command(args,log,deadline,env=None):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    if deadline-time.monotonic()<5:raise TimeoutError('Session budget exhausted')
    print('[RUN]',log,flush=True)
    with log.open('a') as f:
        proc=subprocess.Popen([str(x) for x in args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:ret=proc.wait(timeout=max(1,deadline-time.monotonic()))
        except BaseException:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise
    if ret:raise RuntimeError(f'Exit {ret}: {log}\n{log.read_text(errors="replace")[-8000:]}')

PYTHON=sys.executable

def verify_2d(dataset,root):
    from src.datasets import build_dataset,build_eval_transforms
    from scripts.kaggle.auto_acquire import EXPECTED
    import torch
    from PIL import Image
    digest=hashlib.sha256(); ids={}; fingerprints={}
    for part in ('train','val','test'):
        manifest=root/'splits'/dataset/(part+'.txt')
        if not manifest.is_file():raise FileNotFoundError(manifest)
        data=build_dataset(dataset,str(root),split=part,image_size=352,transform=build_eval_transforms(image_size=352));members=[]
        if not len(data):raise ValueError('Empty split')
        for i,(sid,img,mask) in enumerate(data.samples):
            if sid in ids:raise ValueError('Repeated sample ID '+sid)
            ids[sid]=(Path(img),Path(mask));members.append(sid)
            sample=data[i]
            if sample['image'].shape!=(3,352,352) or sample['mask'].shape!=(1,352,352) or not torch.isfinite(sample['image']).all() or not torch.isfinite(sample['mask']).all() or not ((sample['mask']==0)|(sample['mask']==1)).all():raise ValueError('Invalid prepared sample '+sid)
        fingerprints[part]=hashlib.sha256(('\n'.join(sorted(members))+'\n').encode()).hexdigest()
    if len(ids)!=EXPECTED[dataset]:raise ValueError(f'Expected {EXPECTED[dataset]} samples; found {len(ids)}')
    for sid,(img,mask) in sorted(ids.items()):digest.update((sid+'\0').encode());digest.update(sha(img).encode());digest.update(sha(mask).encode())
    return {'dataset':dataset,'dataset_content_sha256':digest.hexdigest(),'split_membership_sha256':fingerprints,'samples':len(ids),'historical_split_status':'unverified unless supplied fingerprints match'}

def prepare_2d(dataset,base,deadline):
    root=base/'data'; logs=base/'dataset_logs'; receipt=base/'sources'/(dataset+'.json'); source=os.getenv('BT_DATA_'+dataset.upper()+'_SOURCE'); z=os.getenv('BT_DATA_'+dataset.upper()+'_ZIP')
    if not (root/'processed'/dataset/'metadata.csv').is_file() or not (root/'splits'/dataset/'test.txt').is_file():
        args=[PYTHON,'scripts/prepare_dataset.py','--dataset',dataset,'--data-root',root,'--image-size','352']
        if source:args+=['--source-dir',source,'--force']
        elif z:args+=['--zip-path',z,'--force']
        else:
            command([PYTHON,'scripts/kaggle/auto_acquire.py','--dataset',dataset,'--cache',base/'sources'],logs/(dataset+'_acquire.log'),deadline)
            args+=['--source-dir',json.loads(receipt.read_text())['path'],'--skip-raw-copy','--force']
        command(args,logs/(dataset+'_prepare.log'),deadline)
        args=[PYTHON,'scripts/make_splits.py','--dataset',dataset,'--data-root',root,'--image-size','352','--seed','42']
        if dataset in {'isbi2012','cvc_clinicdb','cvc_colondb','etis'}:args+=['--strategy','contiguous']
        command(args,logs/(dataset+'_split.log'),deadline)
        if os.getenv('BT_SPLITS_DIR'):
            for part in ('train','val','test'):shutil.copy2(Path(os.environ['BT_SPLITS_DIR'])/dataset/(part+'.txt'),root/'splits'/dataset/(part+'.txt'))
    audit=verify_2d(dataset,root)
    if os.getenv('BT417_HISTORICAL_FINGERPRINTS'):
        reference=json.loads(Path(os.environ['BT417_HISTORICAL_FINGERPRINTS']).read_text())[dataset]
        for k in ('dataset_content_sha256','split_membership_sha256'):
            if reference[k]!=audit[k]:raise ValueError('Historical dataset/split fingerprint mismatch: '+dataset)
        audit['historical_split_status']='matched supplied historical fingerprints'
    write_json(base/'dataset_audits'/(dataset+'.json'),audit);return audit

def config(row,base,out,source,commit,batch):
    import yaml
    model=row['model'];cfg=yaml.safe_load((ROOT/'configs/fair'/f'{model}.yaml').read_text())
    cfg['experiment']={'name':'training','output_root':str(out)}
    cfg['data'].update(dataset=row['dataset'],root=str(base/'data'),batch_size=batch,image_size=352)
    cfg['train'].update(epochs=int(row['epochs']),t_max=int(row['epochs']),seed=int(row['seed']),gradient_accumulation_steps=6//batch,device='cuda:0')
    cfg['model']={'name':model,'source_dir':str(source),'source_commit':commit,'image_size':352,'in_channels':3,'num_classes':1}
    if model=='afdseg':cfg['train'].update(use_aux_outputs_loss=True,aux_output_weights=[1.0])
    return cfg

def valid_completion(out,row):
    p=out/'complete.json'
    if not p.exists():return False
    obj=json.loads(p.read_text());return bool(obj.get('evidence')) and obj['row']==row and obj['manifest_sha256']==sha(ROOT/'BT_UNET_PLAN_AUTO_417.csv') and all((out/k).is_file() and sha(out/k)==v for k,v in obj['evidence'].items())

def env_for(gpu):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1');return env

def run_analyses(row,base,out,env,deadline):
    ckpt=out/'training/checkpoints/best.pt'; dest=out/'analysis';dest.mkdir(exist_ok=True)
    logs=out/'logs';ds=row['dataset'];model=row['model']
    if not (dest/'efficiency.json').is_file():command([PYTHON,'scripts/revision/benchmark_inference.py','--checkpoint',ckpt,'--device','cuda:0','--output',dest/'efficiency.json'],logs/'efficiency.log',deadline,env)
    if not (dest/'size.csv').is_file():command([PYTHON,'scripts/revision/analyze_object_size.py','--runs',f'{model}={out/"evaluation/per_image.csv"}','--output',dest/'size.csv'],logs/'size.log',deadline,env)
    kinds=['motion_blur','low_contrast']+(['glare'] if ds!='isbi2012' else [])
    for kind in kinds:
        for severity in (1,2,3):
            folder=dest/kind/str(severity)
            if (folder/'summary.json').is_file():continue
            command([PYTHON,'scripts/revision/evaluate_revision.py','--checkpoint',ckpt,'--dataset',ds,'--data-root',base/'data','--device','cuda:0','--corruption',kind,'--severity',severity,'--seed',42,'--output-dir',folder],logs/f'{kind}_{severity}.log',deadline,env)
    write_json(dest/'complete.json',{'status':'completed','checkpoint_sha256':sha(ckpt),'note':'new baseline analyses only; historical evidence not fabricated'})

def profile_configuration(row,base,gpu,deadline,sources):
    """Validate a real minibatch and persist the exact successful training config."""
    import yaml
    out=base/'experiments'/row['id'];out.mkdir(parents=True,exist_ok=True)
    source,commit=sources[row['model']];cfgpath=out/'config.yaml';profile=out/'profile.json'
    if cfgpath.exists():
        cfg=yaml.safe_load(cfgpath.read_text())
        expected=config(row,base,out,source,commit,int(cfg['data']['batch_size']))
        if cfg!=expected:raise ValueError('Resume configuration mismatch')
        report=json.loads(profile.read_text())
        if report.get('status')!='real_minibatch_forward_backward_optimizer_pass' or report.get('model')!=row['model'] or report.get('upstream_commit')!=commit:
            raise ValueError('Missing or mismatched real-minibatch profile')
        return cfg
    for batch in (6,3,2,1):
        cfg=config(row,base,out,source,commit,batch);candidate=out/'candidate.yaml';candidate.write_text(yaml.safe_dump(cfg,sort_keys=False))
        # Do not interpret stale OOM text from an earlier attempt as this attempt.
        log=out/'logs'/f'profile_b{batch}.log'
        if log.exists():
            index=1
            while log.with_suffix(f'.previous{index}.log').exists():index+=1
            log.rename(log.with_suffix(f'.previous{index}.log'))
        try:command([PYTHON,'-m','scripts.revision.validate_auto417_baseline','--config',candidate,'--output',profile],log,deadline,env_for(gpu))
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower() and batch!=1:continue
            raise
        candidate.replace(cfgpath);return cfg
    raise RuntimeError('No successful minibatch profile')


def preflight_models(rows,base,deadline,sources,blocked):
    """Run one real GPU profile per requested model before launching workers.

    A shared failure defers that model's pending jobs, not historical results or
    independent models. Never publish a profile as an experimental result.
    """
    for model in sorted(sources):
        candidates=[r for r in rows if r['model']==model and r['dataset'] not in blocked and model not in blocked and not valid_completion(base/'experiments'/r['id'],r)]
        if not candidates:continue
        row=candidates[0]
        try:
            profile_configuration(row,base,0,deadline,sources)
            print('[MODEL PREFLIGHT PASSED]',model,row['experiment_number'],flush=True)
        except Exception as exc:
            blocked[model]=f'GPU preflight failed for ID {row["experiment_number"]}: {exc}'
            print('[MODEL PREFLIGHT BLOCKED]',model,traceback.format_exc(),flush=True)


def process(row,base,gpu,deadline,sources,audits,analyses):
    out=base/'experiments'/row['id'];out.mkdir(parents=True,exist_ok=True)
    if valid_completion(out,row):
        if analyses and not row['dataset'].startswith('msd'): run_analyses(row,base,out,env_for(gpu),deadline)
        return 'already_complete'
    if (out/'complete.json').exists():raise RuntimeError('Completed evidence changed; will not overwrite')
    env=env_for(gpu);model=row['model'];ds=row['dataset'];logs=out/'logs'
    if ds.startswith('msd'):
        command([PYTHON,'scripts/revision/run_volumetric.py','--auto417','--row',json.dumps(row),'--split',base/'dataset_audits'/(ds+'_split.json'),'--output',out],logs/'3d.log',deadline,env)
        means=json.loads((out/'test_summary.json').read_text());files=['best.pt','recovery.pt','identity.json','history.json','per_volume.csv','test_summary.json'];protocol='native_3d_separate_metrics'
    else:
        cfgpath=out/'config.yaml'
        profile_configuration(row,base,gpu,deadline,sources)
        auditfile=out/'dataset_audit.json'
        if auditfile.exists() and json.loads(auditfile.read_text())!=audits[ds]:raise ValueError('Prepared dataset identity changed')
        write_json(auditfile,audits[ds])
        for part in ('train','val','test'):
            target=out/'split_manifests'/f'{part}.txt';target.parent.mkdir(exist_ok=True);shutil.copy2(base/'data'/'splits'/ds/f'{part}.txt',target)
        recovery=out/'recovery.pt';ckpt=out/'training/checkpoints/best.pt';evaldir=out/'evaluation'
        # Same original trainer, loss and evaluation, in new process with new registry entries.
        history_file=out/'training/results/history.csv'
        if not ckpt.is_file() or not (out/'training/checkpoints/last.pt').is_file() or not history_file.is_file() or len(read(history_file))!=int(row['epochs']):
            command([PYTHON,'scripts/train_one.py','--model',model,'--dataset',ds,'--config',cfgpath,'--recovery-path',recovery],logs/'train.log',deadline,env)
        command([PYTHON,'scripts/revision/evaluate_revision.py','--checkpoint',ckpt,'--dataset',ds,'--data-root',base/'data','--batch-size','4','--device','cuda:0','--save-predictions','--output-dir',evaldir],logs/'eval.log',deadline,env)
        summary=json.loads((evaldir/'summary.json').read_text());means=summary['metrics_mean']
        validate_auto417_summary(int(row['experiment_number']),row,summary)
        if summary['checkpoint_sha256']!=sha(ckpt) or summary['training_seed']!=int(row['seed']) or summary['dataset']!=ds or summary['model']!=model:raise ValueError('Evaluation identity mismatch')
        if any(not isinstance(means.get(k),(float,int)) or not math.isfinite(means[k]) for k in METRICS[:6]):raise ValueError('Missing core result')
        files=['config.yaml','profile.json','dataset_audit.json','training/checkpoints/best.pt','training/checkpoints/last.pt','training/results/history.csv','training/resolved_train_config.yaml','training/training_provenance.json','evaluation/summary.json','evaluation/per_image.csv','recovery.pt',*[f'split_manifests/{p}.txt' for p in ('train','val','test')]]
        protocol='official_source_controlled_training_not_native_reproduction'
    # Include prediction evidence in the completion record.
    prediction_dirs=[out/'predictions'] if ds.startswith('msd') else [out/'evaluation/masks',out/'evaluation/probabilities']
    for folder in prediction_dirs:
        if not folder.is_dir() or not any(folder.iterdir()):raise ValueError('Missing saved predictions: '+str(folder))
        files.extend(str(f.relative_to(out)) for f in sorted(folder.rglob('*')) if f.is_file())
    # Preserve every file, no deletion of scratch or old results. Mark metrics with undefined values honestly.
    clean={k:(float(v) if isinstance(v,(int,float)) and math.isfinite(v) else None) for k,v in means.items()}
    write_json(out/'complete.json',{'row':row,'manifest_sha256':sha(ROOT/'BT_UNET_PLAN_AUTO_417.csv'),'protocol':protocol,'metrics':clean,'undefined_metrics':[k for k in METRICS if clean.get(k) is None] if not ds.startswith('msd') else [],'evidence':{f:sha(out/f) for f in files}})
    if analyses and not ds.startswith('msd'):run_analyses(row,base,out,env,deadline)
    return 'complete'

def export(base):
    completed=[]; pending=[]
    for row in plan()[363:]:
        out=base/'experiments'/row['id']
        if valid_completion(out,row):
            obj=json.loads((out/'complete.json').read_text());completed.append({'experiment_number':row['experiment_number'],'experiment_id':row['id'],'dataset':row['dataset'],'model':row['model'],'seed':row['seed'],'epochs':row['epochs'],**obj['metrics']})
        else:pending.append(int(row['experiment_number']))
    for name,records in [('new_2d_results',[r for r in completed if not r['dataset'].startswith('msd')]),('new_3d_results',[r for r in completed if r['dataset'].startswith('msd')])]:
        if name=='new_2d_results':
            _write_csv(base/(name+'.csv'),[dict(r,status='complete',variant='') for r in records],COLUMNS)
        else:
            fields=['experiment_number','experiment_id','dataset','model','seed','epochs'];fields+=sorted(set().union(*(r.keys() for r in records))-set(fields)) if records else []
            _write_csv(base/(name+'.csv'),records,fields)
    # Preserve the frozen CSV itself; combined report is a separate derived file.
    historical=read(ROOT/'configs/auto417/historical363.csv')
    manifest=plan()
    new2d=[r for r in completed if not r['dataset'].startswith('msd')]
    _write_csv(base/'master_2d_results.csv',[dict(r,status='complete',variant=manifest[int(r['experiment_number'])-1]['variant']) for r in historical]+[dict(r,status='complete',variant='') for r in new2d],COLUMNS)
    write_json(base/'status.json',{'historical_entries_preserved':363,'total_planned_entries':411,'new_planned_entries':48,'new_completed':len(completed),'pending_new_ids':pending})
    return pending

def main():
    p=argparse.ArgumentParser();p.add_argument('--ranges',default=DEFAULT_RANGES);p.add_argument('--workdir',required=True);p.add_argument('--hours',type=float,default=11.5);p.add_argument('--workers',type=int,choices=[1,2],default=2);p.add_argument('--plan-only',action='store_true');p.add_argument('--analyses',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--afdseg-commit',default='');p.add_argument('--transunet-commit',default='');a=p.parse_args();rows=select(a.ranges)
    if not .25<=a.hours<=12:raise ValueError('hours must be 0.25–12')
    print('Selected',[(r['experiment_number'],r['dataset'],r['model']) for r in rows]);print('Historical 363 locked; new IDs only')
    if a.plan_only:return 0
    base=Path(a.workdir).resolve();base.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+a.hours*3600-120
    import torch
    torch.set_num_threads(2)
    from src.models.official.source417 import install
    if not torch.cuda.is_available():raise RuntimeError('Enable Kaggle GPU')
    workers=min(a.workers,torch.cuda.device_count());sources={};audits={};blocked={};errors=[]
    # Serialize preparation, never race two extraction processes.
    for m in sorted({r['model'] for r in rows if not r['dataset'].startswith('msd')}):
        try:sources[m]=install(m,base/'upstream',getattr(a,m+'_commit'))
        except Exception as exc:blocked[m]=str(exc);print('[SOURCE BLOCKED]',m,exc,flush=True)
    for ds in sorted({r['dataset'] for r in rows if r['model'] not in blocked}):
        try:
            if ds.startswith('msd'):
                command([PYTHON,'-m','scripts.kaggle.acquire_msd','--dataset',ds,'--base',base/'msd','--output',base/'dataset_audits'/(ds+'_split.json')],base/'dataset_logs'/(ds+'.log'),deadline)
            else:audits[ds]=prepare_2d(ds,base,deadline)
        except Exception as exc:blocked[ds]=str(exc);print('[DATA BLOCKED]',ds,traceback.format_exc(),flush=True)
    # Test actual source, forward/backward, optimizer, inference and reload before parallel jobs.
    preflight_models(rows,base,deadline,sources,blocked)
    write_json(base/'blocked.json',blocked)
    if a.preflight_only:
        return int(bool(blocked))
    jobs=[r for r in rows if r['dataset'] not in blocked and r['model'] not in blocked]
    # Each worker dynamically obtains next job; independent GPUs, immutable data.
    import queue
    q=queue.Queue();[q.put(r) for r in jobs]
    def worker(gpu):
        while not q.empty() and time.monotonic()<deadline-60:
            try:r=q.get_nowait()
            except queue.Empty:return
            try:print('[JOB]',r['experiment_number'],gpu,process(r,base,gpu,deadline,sources,audits,a.analyses),flush=True)
            except Exception as e:
                errors.append({'id':r['id'],'error':str(e)});print('[FAILED]',r['id'],traceback.format_exc(),flush=True)
            finally:q.task_done()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(worker,range(workers)))
    write_json(base/'errors.json',errors);pending=export(base);print('Remaining new IDs',pending,flush=True)
    return int(bool(blocked or errors or any(int(r['experiment_number']) in pending for r in rows)))
if __name__=='__main__':raise SystemExit(main())
