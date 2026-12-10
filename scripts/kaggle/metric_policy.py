"""Dataset-level reporting for AUTO-441; raw 24-metric exports stay unchanged.

Reporting readiness is independent of training completion. No model-dependent
selection of metrics, no imputation, and no automatic retraining.
"""
from __future__ import annotations
import csv
import math
from collections import Counter
from pathlib import Path
from scripts.kaggle.results_export import MAIN, EXTRA, COLUMNS, _write_csv
from scripts.kaggle.extension441 import BUDGETS, BASELINES

CORE_DATASETS = ('kvasir_seg', 'hyper_kvasir_seg', 'kvasir_instrument', 'isbi2012', 'bus_uclm')
EXTENDED_DATASETS = ('cvc_clinicdb', 'cvc_colondb', 'etis', 'isic2018')
CORE_DATASETS_402 = tuple(d for d in CORE_DATASETS if d!='bus_uclm')
EXTENDED_DATASETS_402 = tuple(d for d in EXTENDED_DATASETS if d!='isic2018') + ('ph2',)
BOUNDARY = EXTRA[:9]
RELIABILITY = EXTRA[9:]


def required_metrics(dataset):
    if dataset in CORE_DATASETS:
        return MAIN
    if dataset in EXTENDED_DATASETS or dataset=='ph2':
        return MAIN + EXTRA
    raise ValueError(f'Unknown AUTO-441 dataset: {dataset}')


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def is_main(spec):
    if spec['dataset']=='ph2':
        from scripts.kaggle.extension402 import main_run
        return main_run(spec)
    return (spec['dataset'] in BUDGETS and spec['model'] in (*BASELINES, 'dapr_unet')
            and int(spec['epochs']) == BUDGETS[spec['dataset']]
            and (spec['type'] == 'standard' or
                 (spec['type'] == 'revision' and spec['group'] == 'convergence')))


def write_policy_reports(base, plan, rows):
    """Write a fixed main-benchmark metric set per dataset and an audit queue."""
    if len(plan) not in (402,441) or len(rows) != len(plan):
        raise ValueError('Metric policy requires complete AUTO-402 or AUTO-441 plan')
    budgets=BUDGETS
    if len(plan)==402:
        from scripts.kaggle.extension402 import BUDGETS as budgets
    base = Path(base)
    coverage, audit = [], []
    for dataset in budgets:
        metrics = required_metrics(dataset)
        matched = [(s,r) for s,r in zip(plan, rows) if s['dataset'] == dataset and is_main(s)]
        expected = {(m,seed) for m in (*BASELINES,'dapr_unet') for seed in (42,1337,2024)}
        if len(matched) != 39 or {(s['model'],int(s['seed'])) for s,r in matched} != expected:
            raise ValueError(f'Incomplete main benchmark roster: {dataset}')
        reported = []
        counts = Counter()
        for spec, row in matched:
            if row['experiment_id'] != spec['id']:
                raise ValueError('Plan/result identity mismatch')
            missing = [k for k in metrics if not finite(row.get(k))]
            trained = row.get('status') == 'complete'
            status = ('pending_training' if not trained else
                      'metrics_unavailable_or_undefined' if missing else 'reported')
            counts[status] += 1
            reported.append({**row, 'reporting_status':status})
            if trained and missing:
                audit.append({**{k:row[k] for k in COLUMNS[:7]},
                              'missing_or_undefined_metrics':';'.join(missing),
                              'action':'inspect original summary/defined counts; recover from verified archive or checkpoint; no automatic retraining'})
        _write_csv(base/f'BT_UNET_DATASET_{dataset}.csv', reported,
                   COLUMNS[:8]+('reporting_status',)+metrics)
        coverage.append({'dataset':dataset,'metrics_per_model':len(metrics),'planned':39,
                         'training_complete':39-counts['pending_training'],
                         'all_required_numeric':counts['reported'],
                         'completed_with_unavailable_or_undefined':counts['metrics_unavailable_or_undefined'],
                         'pending_training':counts['pending_training']})
    _write_csv(base/'BT_UNET_METRIC_COVERAGE_AUTO.csv',coverage,tuple(coverage[0]))
    _write_csv(base/'BT_UNET_METRIC_RECOVERY_AUTO.csv',audit,
               COLUMNS[:7]+('missing_or_undefined_metrics','action'))
    return coverage, audit


def recover_summary_metrics(row, summary, evidence, expected):
    """Fill only missing extended values from the same clean evaluation.

    Legacy summaries lacking protocol fields are deliberately not upgraded.
    Numeric values in paper_row.json are never replaced.
    """
    from scripts.kaggle.results_export import _metric
    required = {'dataset':expected['dataset'], 'model':expected['model'],
                'training_seed':int(expected['seed']), 'split':'test', 'corruption':'clean',
                'removed_frequency_band':'none', 'threshold':0.5,
                'input_resolution':int(expected['image_size']), 'boundary_tolerance_pixels':2}
    if (any(summary.get(k) != v for k,v in required.items()) or
            summary.get('metric_protocol_extended') != ('macro per-image, surface dice tolerance equals boundary tolerance; AP is tie-aware; MCC undefined when denominator zero; foreground prediction ECE bins only p>=0.5') or
            summary.get('checkpoint_sha256') != evidence.get('checkpoint_sha256') or
            not summary.get('num_samples') or summary.get('num_samples') != evidence.get('test_sample_count')):
        return []
    if any(not finite(_metric(summary,k)) or abs(float(row[k])-float(_metric(summary,k))) > 1e-9 for k in MAIN):
        return []
    recovered = []
    for k in EXTRA:
        value = _metric(summary,k)
        if not finite(row.get(k)) and finite(value):
            row[k] = value
            recovered.append(k)
    return recovered
