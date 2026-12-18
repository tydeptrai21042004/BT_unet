"""Combine independent compact session ZIPs without inventing missing rows."""
import argparse,json,hashlib,shutil,zipfile
from pathlib import Path
from scripts.kaggle.extension456 import MANIFEST,plan,selected,sha
from scripts.kaggle.pending456 import summarize
from scripts.kaggle.busbra_acquire import atomic_json

def merge(zips,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);identity=None;audit=None
    for path in zips:
        with zipfile.ZipFile(path) as z:
            if z.testzip():raise ValueError('Corrupt ZIP: '+str(path))
            src=json.loads(z.read('source_identity.json'));info=json.loads(z.read('dataset_audit.json'))
            key=(src['repo_commit'],src['manifest_sha256'])
            if key[1]!=sha(MANIFEST):raise ValueError('Manifest mismatch')
            if identity is not None and key!=identity:raise ValueError('Different GitHub revision or manifest')
            if audit is not None and info!=audit:raise ValueError('Dataset preparation/split mismatch')
            identity=key;audit=info
            allowed={r['id'] for r in selected(int(src['session']))}
            for name in z.namelist():
                p=Path(name)
                if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe zip path')
                if name.endswith('/') or p.parts[0] not in ('experiments','qualitative','data'):continue
                if p.parts[0]=='experiments' and (len(p.parts)<3 or p.parts[1] not in allowed):raise ValueError('Foreign experiment ID')
                if p.parts[0]=='data' and p.parts[:3]!=('data','splits','bus_bra'):raise ValueError('Unexpected data file')
                if p.suffix not in ('.json','.csv','.txt','.yaml','.png'):raise ValueError('Unexpected artifact')
                # Import only completed evidence; partial config/profile from resumed sessions may differ.
                if p.parts[0]=='experiments' and f'experiments/{p.parts[1]}/complete.json' not in z.namelist():continue
                content=z.read(name);dest=out/p;dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists() and dest.read_bytes()!=content:raise ValueError('Conflicting evidence: '+name)
                dest.write_bytes(content)
    if audit is None:raise ValueError('No result archive')
    atomic_json(out/'dataset_audit.json',audit)
    atomic_json(out/'merged_identity.json',{'repo_commit':identity[0],'manifest_sha256':identity[1]})
    pending=summarize(out,plan()[411:],audit)
    # Avoid ranking mixed hardware/software latency as a unified benchmark.
    import csv
    with (out/'BUS_BRA_PANEL_E.csv').open() as f:eff=list(csv.DictReader(f))
    groups=sorted({(r['gpu_name'],r['torch_version']) for r in eff})
    atomic_json(out/'efficiency_comparability.json',{'hardware_software_groups':groups,'same_reported_gpu_and_torch':len(groups)==1,
          'note':'If hardware/software differ, remeasure latency on one standardized GPU before paper comparison. MACs are conv/linear only, not full FLOPs.'})
    return pending
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('zips',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    pending=merge(a.zips,a.output);print('Missing experiments:',pending)
