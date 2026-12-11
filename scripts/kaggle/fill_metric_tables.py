#!/usr/bin/env python3
"""Fill blank cells in the unified manuscript from an identity-checked AUTO CSV.

Existing nonblank cells are never changed. A conflicting row is left entirely
unchanged, including its extended panels, and reported for manual review.
"""
from __future__ import annotations
import argparse
import csv
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.kaggle.metric_policy import BOUNDARY, RELIABILITY, EXTENDED_DATASETS, EXTENDED_DATASETS_402, finite, is_main
from scripts.kaggle.results_export import MAIN

PANELS = [('441-experiments', 5, MAIN), ('441-experiments-boundary', 1, BOUNDARY),
          ('441-experiments-reliability', 1, RELIABILITY)]
ROW = re.compile(r'^(\d+)\s*&.*?\\\\[ \t]*$', re.M)


def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fill(source, rows, plan):
    if len(plan) not in (402,441):
        raise ValueError('Expected 402- or 441-entry plan')
    panels=[(label.replace("441",str(len(plan))),prefix,metrics) for label,prefix,metrics in PANELS]
    extended=EXTENDED_DATASETS_402 if len(plan)==402 else EXTENDED_DATASETS
    expected = {i:p for i,p in enumerate(plan,1)}
    ext_ids = {i for i,p in expected.items() if p['dataset'] in extended and is_main(p)}
    data = {}
    for r in rows:
        n = int(r['experiment_number'])
        if n in data or n not in expected:
            raise ValueError(f'Duplicate/out-of-range row {n}')
        p = expected[n]
        if r['experiment_id'] != p['id'] or any(str(r[k]) != str(p[k]) for k in ('dataset','model','variant','seed','epochs')):
            raise ValueError(f'Experiment identity mismatch at {n}')
        data[n] = r
    def get_rows(text, label, prefix, metrics):
        start = text.index(r'\label{tab:'+label+'}')
        end = text.index(r'\end{longtable}', start)
        block = text[start:end]
        found = {}
        for m in ROW.finditer(block):
            n = int(m.group(1)); parts = m.group(0).rstrip().removesuffix('\\\\').split('&')
            if n in found or len(parts) != prefix+len(metrics):
                raise ValueError(f'Bad table row {label}: {n}')
            found[n] = (m, parts)
        if set(found) != (set(expected) if prefix == 5 else ext_ids):
            raise ValueError(f'Manuscript row IDs do not match policy in {label}')
        return start, end, block, found
    conflicts = set()
    for label,prefix,metrics in panels:
        _,_,_,found = get_rows(source,label,prefix,metrics)
        for n,(_,parts) in found.items():
            r = data.get(n,{})
            if r.get('status') != 'complete': continue
            for j,k in enumerate(metrics,prefix):
                old = parts[j].strip()
                if old and finite(old) and finite(r.get(k)) and abs(float(old)-float(r[k])) > 5e-7:
                    conflicts.add(n)
    filled=0
    for label,prefix,metrics in panels:
        start,end,block,found = get_rows(source,label,prefix,metrics)
        for n,(m,parts) in reversed(list(found.items())):
            r = data.get(n,{})
            if n in conflicts or r.get('status') != 'complete' or not all(finite(r.get(k)) for k in MAIN): continue
            changed=False
            for j,k in enumerate(metrics,prefix):
                if not parts[j].strip() and finite(r.get(k)):
                    parts[j] = f' {float(r[k]):.6f} '; filled+=1;changed=True
            if changed:
                block=block[:m.start()]+'&'.join(parts)+r'\\'+block[m.end():]
        source=source[:start]+block+source[end:]
    return source, filled, sorted(conflicts)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tex',required=True,type=Path)
    ap.add_argument('--results',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--plan402',action='store_true')
    a=ap.parse_args()
    if a.tex.resolve()==a.output.resolve():
        raise ValueError('Use a new output file to preserve the original manuscript')
    output,filled,conflicts=fill(a.tex.read_text(encoding='utf-8'),read_csv(a.results),read_csv(ROOT/f'BT_UNET_PLAN_AUTO_{402 if a.plan402 else 441}.csv'))
    with a.output.open('x',encoding='utf-8') as handle:
        handle.write(output)
    print('New numeric cells:',filled,'Conflicting runs left unchanged:',conflicts)
    if conflicts: raise SystemExit(2)

if __name__=='__main__': main()
