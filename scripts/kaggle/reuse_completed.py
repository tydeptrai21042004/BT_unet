"""Import already completed compact AUTO rows from explicit archived evidence.
Archive identity checks do not prove that old sessions used identical sample membership.
Original archives remain the source of evidence; no old scores are synthesized.
"""
from __future__ import annotations
import csv, io, json, math, zipfile
from pathlib import Path
from scripts.kaggle.results_export import MAIN, EXTRA
from scripts.kaggle.metric_policy import finite, recover_summary_metrics

def compatible_plan(source, current):
    if len(current)==402:
        if source==current: return True
        if len(source) not in (165,300,324,441,477): return False
        legacy_size=300 if len(source)<=300 else 324 if len(source)==324 else 441
        legacy_path=Path(__file__).resolve().parents[2]/f'BT_UNET_PLAN_AUTO_{legacy_size}.csv'
        with legacy_path.open(newline='') as f: legacy=list(csv.DictReader(f))
        return source[:min(len(source),legacy_size)]==legacy[:min(len(source),legacy_size)]
    if len(source) in (165,300,324,441) and source == current[:len(source)]:
        return True
    if len(current)==441 and len(source)==477 and source[:441]==current:
        return True  # previously distributed 477 plan: ignore rows outside the retained prefix
    if len(current) in (324,441) and len(source) in (165,300):
        # Compare against the shipped, immutable pre-revision plan, never accept
        # old results just because an experiment number happens to match.
        legacy_path=Path(__file__).resolve().parents[2]/'BT_UNET_PLAN_AUTO_300.csv'
        with legacy_path.open(newline='') as f: legacy=list(csv.DictReader(f))
        return source==legacy[:len(source)]
    return False

def read_archives(directory, current_plan, current_specs=None):
    records={}
    by_id={r['id']: (i,r) for i,r in enumerate(current_plan,1)}
    paths=sorted(Path(directory).rglob('BT_UNET_SESSION_AUTO_*.zip'))
    for archive in paths:
        with zipfile.ZipFile(archive) as z:
            manifest=json.loads(z.read('session_bundle_manifest.json'))
            if manifest.get('scope')!='AUTO': continue
            plan=list(csv.DictReader(io.StringIO(z.read('BT_UNET_PLAN_AUTO.csv').decode())))
            if not compatible_plan(plan,current_plan):
                raise ValueError(f'Incompatible plan in {archive}')
            listed=set(map(int,manifest.get('completed_experiment_numbers',[])))
            found=set()
            for entry in manifest.get('archives',[]):
                if entry.get('format')!='compact_metrics':
                    continue # original nested archives need the separate merge tool
                prefix='completed_jobs/'+entry['name']+'/'
                row=json.loads(z.read(prefix+'paper_row.json'))
                n=int(row['experiment_number'])
                if n not in listed or n in found or not 1<=n<=len(plan): raise ValueError(f'Invalid index in {archive}: {n}')
                expected=plan[n-1]
                for k in ('dataset','model','variant','seed','epochs'):
                    if str(row.get(k,''))!=str(expected[k]): raise ValueError(f'Row {n}: {k} mismatch')
                if row['experiment_id']!=expected['id'] or row['status']!='complete' or any(not math.isfinite(float(row[k])) for k in MAIN): raise ValueError(f'Invalid complete row {n}')
                evidence=json.loads(z.read(prefix+'provenance.json'))
                if evidence.get('experiment',{}).get('id')!=expected['id'] or not evidence.get('checkpoint_sha256') or evidence.get('test_split')!='test': raise ValueError(f'Invalid provenance for {n}')
                found.add(n)
                mapped=by_id.get(expected['id'])
                if mapped is None:
                    continue  # old proposal or retired comparison, never import into revised queue
                target_n,target=mapped
                if {k:v for k,v in expected.items() if k!='experiment_number'}!={k:v for k,v in target.items() if k!='experiment_number'}: raise ValueError(f'Current plan metadata mismatch for {n}')
                if current_specs is not None and evidence['experiment']!=current_specs[target_n-1]: raise ValueError(f'Full experiment configuration mismatch for {n}')
                if expected['id'].startswith('h2__') and evidence['experiment'].get('fourier_hermitian_constraint') is not True:
                    raise ValueError(f'Missing revised operator provenance for {n}')
                # Reuse the original held-out evaluation, never replace a numeric cell.
                recovered = []
                summary_path = prefix+'evaluations/'+expected['dataset']+'/summary.json'
                if summary_path in z.namelist():
                    summary = json.loads(z.read(summary_path))
                    recovered = recover_summary_metrics(row, summary, evidence, expected)
                # Recover failure rates and existing per-image metrics without running the model.
                per_image=prefix+'evaluations/'+expected['dataset']+'/per_image.csv'
                if per_image in z.namelist():
                    per=list(csv.DictReader(io.StringIO(z.read(per_image).decode())))
                    if per and len(per)==evidence.get('test_sample_count'):
                        if {'complete_miss','empty_ground_truth','empty_prediction','distance_defined'}.issubset(per[0]):
                            positives=sum(int(float(r['empty_ground_truth']))==0 for r in per)
                            if positives and row.get('complete_miss_rate','---')=='---': row['complete_miss_rate']=f"{sum(int(float(r['complete_miss'])) for r in per)/positives:.6f}"
                            if row.get('empty_prediction_rate','---')=='---': row['empty_prediction_rate']=f"{sum(int(float(r['empty_prediction'])) for r in per)/len(per):.6f}"
                            if row.get('undefined_distance_rate','---')=='---': row['undefined_distance_rate']=f"{sum(int(float(r['distance_defined']))==0 for r in per)/len(per):.6f}"
                provenance = {'source_archive':str(archive),'source_provenance':evidence,
                              'source_commit':manifest.get('git_commit'),
                              'recovered_from_summary':recovered,
                              'reuse_note':'Identity verified; sample membership across sessions must still be audited.'}
                if target_n in records:
                    prior, prior_prov = records[target_n]
                    if any(float(prior[k]) != float(row[k]) for k in MAIN):
                        raise ValueError(f'Conflicting completed row {target_n}; resolve archives explicitly')
                    same_checkpoint = (prior_prov['source_provenance'].get('checkpoint_sha256') == evidence.get('checkpoint_sha256'))
                    for k in EXTRA:
                        if finite(prior.get(k)) and finite(row.get(k)) and float(prior[k]) != float(row[k]):
                            raise ValueError(f'Conflicting extended metric {k} in row {target_n}; resolve archives explicitly')
                        if same_checkpoint and not finite(prior.get(k)) and finite(row.get(k)):
                            prior[k] = row[k]
                            prior_prov.setdefault('additional_metric_sources',{})[k] = str(archive)
                    # Never overwrite an earlier numeric result with a blank.
                    continue
                row['experiment_number'] = target_n
                records[target_n] = (row, provenance)
                found.add(n)
            if any(e.get('format')=='compact_metrics' for e in manifest.get('archives',[])) and found!=listed: raise ValueError(f'Incomplete compact archive {archive}')
    return records

def import_rows(directory, plan_csv, compact_root, current_specs=None):
    with Path(plan_csv).open(newline='') as f: plan=list(csv.DictReader(f))
    rows=read_archives(directory,plan,current_specs)
    for n,(row,provenance) in rows.items():
        dest=Path(compact_root)/f'{n:04d}'; dest.mkdir(parents=True,exist_ok=True)
        existing=dest/'paper_row.json'
        if existing.exists() and json.loads(existing.read_text())!=row:
            # A prior import may have fewer metrics. Require matching checkpoint
            # evidence before extending it; do not modify original numeric values.
            local = json.loads(existing.read_text())
            evidence_path = dest/'reuse_provenance.json'
            if not evidence_path.is_file():
                raise ValueError(f'Conflicting local result {n}')
            previous = json.loads(evidence_path.read_text())
            if previous.get('source_provenance',{}).get('checkpoint_sha256') != provenance['source_provenance'].get('checkpoint_sha256'):
                raise ValueError(f'Conflicting local checkpoint {n}')
            if any(str(local.get(k)) != str(row.get(k)) for k in ('experiment_id','dataset','model','variant','seed','epochs')) or any(float(local[k]) != float(row[k]) for k in MAIN):
                raise ValueError(f'Conflicting local result {n}')
            for k in EXTRA:
                if finite(local.get(k)):
                    if finite(row.get(k)) and float(row[k]) != float(local[k]):
                        raise ValueError(f'Conflicting local metric {n}: {k}')
                    row[k] = local[k]
        existing.write_text(json.dumps(row,indent=2)+'\n')
        (dest/'reuse_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return set(rows)


def audit_dataset_identity(compact_root, dataset, current_metadata):
    """Check known archive fingerprints before a new AUTO-402 comparison."""
    keys=('split_membership_sha256','dataset_content_sha256')
    missing=0
    for path in sorted(Path(compact_root).glob('*/reuse_provenance.json')):
        evidence=json.loads(path.read_text())['source_provenance']
        if evidence.get('experiment',{}).get('dataset')!=dataset: continue
        old=evidence.get('training_run',{})
        for key in keys:
            before=old.get(key,{}).get(dataset)
            after=current_metadata.get(key,{}).get(dataset)
            if before is None or after is None: missing+=1; continue
            if before!=after:
                raise ValueError(f'Archived dataset fingerprint mismatch: {dataset} {key} in {path.parent.name}; preserve old result and resolve source/split before training')
    if missing: print(f'[REUSE AUDIT] {dataset}: {missing} unavailable historical fingerprints; comparisons remain provisional.',flush=True)
