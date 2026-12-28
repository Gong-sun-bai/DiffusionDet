#!/usr/bin/env python3
"""汇总配置与已有实验记录；不加载模型、不读取预测、不修改历史运行。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import json
from pathlib import Path
import re
import sys
import tempfile
import os
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.validate_experiment_configs import resolved_config

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = 'docs/reports/lpi-six-models-20261013/comparison.json'
BLOCK_START = '<!-- experiment-summary:lpi:start -->'
BLOCK_END = '<!-- experiment-summary:lpi:end -->'
ID = re.compile(r'(?:(?:yolo-)?(?:sar|lpi)(?:-test)?|(?:flow|ddim)-test)-\d{3}')
AP_KEYS = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rel(path, root):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def compact_snapshot(value, root):
    if not value:
        return None
    return {key: rel(v, root) if key == 'directory' else v for key, v in value.items()
            if key in ('directory', 'archive_sha256', 'tree_sha256', 'file_count')}


def empty_entry(identity):
    return dict(exp_id=identity, kind='smoke' if '-test-' in identity else 'formal',
                status='planned', dataset=None, model=None, config=None, run_dir=None,
                git_commit=None, dirty=None, workspace_status=None, source_snapshot=None, seed=None, budget={},
                parameters={'count': None, 'basis': None}, checkpoints={'best': None, 'final': None},
                metrics={'native_val': {'best': None, 'final': None}, 'unified_test': None},
                timing={'seconds': None, 'basis': None}, evaluations=[], limitations=[],
                evidence={'availability': 'missing', 'sources': []})


def ap_values(row, scale=1):
    return {k: row[k] / scale if row[k] is not None and row[k] >= 0 else None
            for k in AP_KEYS if k in row}


def model_name(cfg):
    if 'model' in cfg:
        return cfg['model']
    model = cfg.get('MODEL', {})
    backbone = model.get('BACKBONE', {}).get('NAME', '')
    if 'timm' in backbone:
        return model.get('TIMM', {}).get('NAME')
    if 'resnet' in backbone:
        return f"ResNet-{model.get('RESNETS', {}).get('DEPTH', 'unknown')}"
    if 'mobilenetv4' in backbone:
        return 'local-MobileNetV4-' + str(model.get('MOBILENETV4', {}).get('SIZE', 'unknown'))
    return None


def config_entries(root):
    result = {}
    paths = sorted((root / 'configs/experiments').rglob('*.yaml')) + sorted((root / 'configs/yolo').rglob('*.yaml'))
    for path in paths:
        cfg = resolved_config(path)
        yolo = 'model' in cfg
        meta = cfg.get('EXPERIMENT', {})
        identity = cfg.get('name', '').split('__')[0] if yolo else meta.get('ID', '')
        if not ID.fullmatch(identity):
            continue
        if identity in result:
            raise ValueError(f'重复实验配置 ID：{identity}')
        e = empty_entry(identity)
        e.update(config=rel(path, root), dataset=('lpi' if '-lpi-' in identity else 'sar_ship') if yolo else meta['DATASET'])
        e['model'] = model_name(cfg) or meta.get('NAME')
        e['seed'] = cfg.get('seed' if yolo else 'SEED')
        solver = cfg.get('SOLVER', {})
        max_iter = solver.get('MAX_ITER')
        epoch_iters = solver.get('EARLY_STOPPING', {}).get('EPOCH_ITERS', 0)
        epochs = cfg.get('epochs') if yolo else None
        if max_iter and epoch_iters > 0 and max_iter % epoch_iters == 0:
            epochs = max_iter // epoch_iters
        e['budget'] = {'batch': cfg.get('batch') if yolo else solver.get('IMS_PER_BATCH'),
                       'max_iter': None if yolo else max_iter, 'epochs': epochs}
        run = root / cfg['project'] / cfg['name'] if yolo else root / meta.get('OUTPUT_ROOT', './runs') / meta['DATASET'] / (identity + '__' + meta['NAME'])
        e['run_dir'] = rel(run, root)
        if path.parent == root / 'configs/experiments/test' or 'screen' in meta.get('NAME', ''):
            e['kind'] = 'screening'
        e['evidence']['sources'] = [rel(path, root)]
        result[identity] = e
    return result


def run_directories(root):
    found = {}
    for pattern in ('runs/*/*', 'runs/yolo/*/*'):
        for path in sorted(root.glob(pattern)):
            identity = path.name.split('__')[0]
            if path.is_dir() and '__' in path.name and ID.fullmatch(identity):
                if identity in found and found[identity] != path:
                    raise ValueError(f'重复运行 ID：{identity}，请先澄清来源')
                found[identity] = path
    return found


def source_files(run):
    names = ('experiment_manifest.json', 'result_summary.json', 'config.yaml', 'best_checkpoint.json',
             'metrics.json', 'log.txt', 'lpi_training.json', 'lpi_preflight.json', 'smoke_summary.json',
             'profile_summary.json', 'flow_pilot_training.json', 'lpi_initialization.json',
             'results.csv', 'last_checkpoint', 'model_best.pth', 'weights/best.pt')
    files = [run / name for name in names if (run / name).is_file()]
    files += sorted(run.glob('evaluations/*/experiment_manifest.json'))
    files += sorted(run.glob('evaluations/*/result_summary.json'))
    files += sorted(run.glob('evaluations/*/evaluation.json'))
    files += sorted(run.glob('evaluations/*/flow_pilot.json'))
    for comparison in sorted(run.glob('evaluations/*/comparison.json')):
        files.append(comparison)
        report = comparison.with_name('report.md')
        if report.is_file():
            files.append(report)
    files += sorted(run.glob('evaluations/*/report/metrics.json'))
    files += sorted(run.glob('evaluations/*/val/manifest.json'))
    files += sorted(run.glob('evaluations/*/test/manifest.json'))
    files += sorted(run.glob('*/result.json'))
    return files


def signature(run):
    return {str(p.relative_to(run)): [p.stat().st_size, p.stat().st_mtime_ns] for p in source_files(run)}


def duration(text):
    if not text:
        return None
    match = re.search(r'(?:(\d+) day[s]?, )?(\d+):(\d+):(\d+(?:\.\d+)?)', text)
    if not match:
        return None
    days, hours, minutes, seconds = match.groups()
    return int(days or 0) * 86400 + int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def native_history(run):
    history = []
    if (run / 'results.csv').is_file():
        with (run / 'results.csv').open() as f:
            for raw in csv.DictReader(f):
                row = {k.strip(): v.strip() for k, v in raw.items()}
                if 'metrics/mAP50-95(B)' in row:
                    history.append({'AP': float(row['metrics/mAP50-95(B)']),
                                    'AP50': float(row['metrics/mAP50(B)']), 'epoch': int(row['epoch'])})
        return history
    metrics = run / 'metrics.json'
    if metrics.is_file():
        with metrics.open() as f:
            for line in f:
                row = json.loads(line)
                if 'bbox/AP' in row:
                    history.append({**ap_values({k: row['bbox/' + k] for k in AP_KEYS if 'bbox/' + k in row}, 100),
                                    'iteration': row.get('iteration')})
    return history


def run_entry(run, base, root, fixed=None):
    e = deepcopy(base)
    old_sources = e['evidence'].get('sources', [])
    e['run_dir'] = rel(run, root)
    e['evidence'] = {'availability': 'available', 'sources': sorted(set(old_sources + [rel(p, root) for p in source_files(run) if p.suffix != '.pth'])), 'signature': signature(run), 'extractor_version': 4}
    manifest = read(run / 'experiment_manifest.json') if (run / 'experiment_manifest.json').is_file() else {}
    training = read(run / 'lpi_training.json') if (run / 'lpi_training.json').is_file() else {}
    info = manifest.get('experiment', {})
    if info and info.get('id') != e['exp_id']:
        raise ValueError(f"目录与清单身份冲突：{run}")
    e['status'] = manifest.get('status', training.get('status', 'unknown'))
    e['dataset'] = info.get('dataset', e['dataset'])
    if (run / 'config.yaml').is_file():
        frozen = resolved_config(run / 'config.yaml')
        e['config'] = e['config'] or rel(run / 'config.yaml', root)
        e['seed'] = frozen.get('seed', frozen.get('SEED', e['seed']))
        solver = frozen.get('SOLVER', {})
        e['budget'] = {**e['budget'], 'batch': frozen.get('batch', solver.get('IMS_PER_BATCH')),
                       'max_iter': solver.get('MAX_ITER'), 'epochs': frozen.get('epochs', e['budget'].get('epochs'))}
        e['model'] = model_name(frozen) or e['model'] or info.get('name')
    executions = manifest.get('execution_history', []) + ([manifest['execution']] if manifest.get('execution') else [])
    first_git = next((x['git'] for x in executions if x.get('git')), training.get('git', {}))
    e['git_commit'] = first_git.get('commit', e['git_commit'])
    e['dirty'] = first_git.get('dirty', bool(first_git['status']) if 'status' in first_git else e['dirty'])
    e['workspace_status'] = first_git.get('status')
    preflight = read(run / 'lpi_preflight.json') if (run / 'lpi_preflight.json').is_file() else {}
    e['source_snapshot'] = compact_snapshot(preflight.get('source_snapshot'), root) or e['source_snapshot']
    legacy_params = manifest.get('model', {})
    if legacy_params.get('parameters_million') is not None:
        e['parameters'] = {'count': None, 'million_recorded': legacy_params['parameters_million'], 'basis': 'historical_state_dict_elements_rounded_million'}
    parameter_evidence = []
    initialization = run / 'lpi_initialization.json'
    if initialization.is_file():
        value = read(initialization).get('parameter_count')
        if value is not None:
            parameter_evidence.append((value, rel(initialization, root)))
    value = training.get('actual_training', {}).get('parameter_count_before_fusion')
    if value is not None:
        parameter_evidence.append((value, rel(run / 'lpi_training.json', root)))
    for bundle in sorted(run.glob('evaluations/*/*/manifest.json')):
        record = read(bundle)
        value = record.get('parameter_count_before_inference_fusion')
        if record.get('status') == 'completed' and value is not None:
            parameter_evidence.append((value, rel(bundle, root)))
    counts = {value for value, source in parameter_evidence}
    if len(counts) > 1:
        raise ValueError(f'参数计数证据冲突：{run}')
    if counts:
        e['parameters'] = {'count': next(iter(counts)),
                           'basis': 'model.parameters_before_fusion_including_frozen_excluding_buffers',
                           'sources': [source for value, source in parameter_evidence]}
    issues = manifest.get('known_issues', [])
    e['limitations'] = list(dict.fromkeys(e['limitations'] + [x.get('detail', str(x)) if isinstance(x, dict) else str(x) for x in issues]))
    history = native_history(run) if not fixed else []
    if history:
        e['metrics']['native_val'] = {'best': max(history, key=lambda r: r['AP']), 'final': history[-1]}
    if manifest.get('results') and not history and not fixed:
        values = ap_values(manifest['results'], 100)
        if values:
            e['metrics']['native_val']['final'] = {**values, 'iteration': manifest['results'].get('iteration')}
    if history:
        e['budget']['observed_last_iteration'] = history[-1].get('iteration')
        e['budget']['observed_last_epoch'] = history[-1].get('epoch')
    termination = manifest.get('execution', {}).get('termination')
    if termination:
        e['termination'] = termination
    best_path = run / 'best_checkpoint.json'
    if best_path.is_file() and not fixed:
        b = read(best_path)
        if b.get('metric_name') == 'bbox/AP':
            value = b['best_metric'] / 100
            observed = e['metrics']['native_val']['best']
            # Some runs choose best only after a warmup window. Use the checkpoint's actual selection.
            chosen = next((r for r in history if r.get('iteration') == b['best_iter']), None)
            if chosen is not None and abs(chosen['AP'] - value) > 1e-9:
                raise ValueError(f'best 指标与训练记录冲突：{run}')
            e['metrics']['native_val']['best'] = {**(chosen or {}), 'AP': value, 'iteration': b['best_iter']}
    best = run / ('weights/best.pt' if e['exp_id'].startswith('yolo-') else 'model_best.pth')
    if best.is_file():
        e['checkpoints']['best'] = rel(best, root)
    checkpoint = run / 'last_checkpoint'
    if checkpoint.is_file():
        e['checkpoints']['final'] = rel(run / checkpoint.read_text().strip(), root)
    elif (run / 'weights/last.pt').is_file():
        e['checkpoints']['final'] = rel(run / 'weights/last.pt', root)
    times = []
    log_texts = fixed.get('training', {}).get('timing_log', []) if fixed else []
    if not fixed and (run / 'log.txt').is_file():
        with (run / 'log.txt').open(errors='replace') as f:
            log_texts = [line.strip() for line in f if 'Total training time:' in line]
    for line in log_texts:
        if 'Total training time:' not in line:
            continue
        sec = duration(line.split('Total training time:')[-1])
        if sec is not None:
            times.append(sec)
    if times:
        e['timing'] = {'seconds': sum(times), 'basis': 'sum_native_Total_training_time', 'recorded': log_texts}
    elif duration(manifest.get('execution', {}).get('training_time')) is not None:
        e['timing'] = {'seconds': duration(manifest['execution']['training_time']), 'basis': 'historical_recorded_training_time'}
    elif (run / 'results.csv').is_file():
        with (run / 'results.csv').open() as f:
            last = list(csv.DictReader(f))[-1]
        e['timing'] = {'seconds': float(last['time']), 'basis': 'native_results_csv_time'}
    if (run / 'smoke_summary.json').is_file():
        smoke = read(run / 'smoke_summary.json')
        e.update(kind='smoke', status=smoke['status'])
        e['timing'] = {'seconds': smoke.get('elapsed_seconds'), 'basis': 'smoke_end_to_end'}
        e['source_experiment'] = smoke.get('source_experiment')
    if (run / 'flow_pilot_training.json').is_file():
        pilot = read(run / 'flow_pilot_training.json')
        e.update(kind='screening', source_experiment=pilot.get('source_experiment'))
        if pilot.get('seconds') is not None:
            e['timing'] = {'seconds': pilot['seconds'], 'basis': 'flow_pilot_training_elapsed'}
    if 'batch-profile' in run.name or (run / 'profile_summary.json').is_file():
        e['kind'] = 'profile'
        profile = read(run / 'profile_summary.json') if (run / 'profile_summary.json').is_file() else None
        rows = profile if isinstance(profile, list) else list((profile or {}).get('candidates', {}).values())
        recorded_trials = [read(p) for p in sorted(run.glob('*/result.json'))]
        rows = recorded_trials or rows
        seeds = {r.get('seed') for r in rows}
        if len(seeds) == 1:
            e['seed'] = next(iter(seeds))
        if rows and e['dataset'] is None:
            e['dataset'] = 'lpi' if 'lpi' in e['exp_id'] else e['dataset']
        e['status'] = profile.get('status', 'unknown') if isinstance(profile, dict) else ('completed' if rows and any(r.get('status') == 'completed' for r in rows) else 'failed' if rows else 'unknown')
        elapsed = [r.get('elapsed_seconds') for r in rows]
        if rows and all(v is not None for v in elapsed):
            e['timing'] = {'seconds': sum(elapsed), 'basis': 'sum_recorded_profile_trials'}
        e['profile'] = {'source_experiment': (profile.get('experiment_id') if isinstance(profile, dict) else rows[0].get('experiment_id') if rows else None),
                        'selected_batch': profile.get('selected_batch') if isinstance(profile, dict) else None,
                        'trials': [{k: row.get(k) for k in ('batch', 'steps', 'status', 'peak_allocated_mib', 'elapsed_seconds')} for row in rows]}
    e['evaluations'] = []
    for path in sorted(run.glob('evaluations/*/result_summary.json')):
        data = read(path)
        if data.get('experiment_id') != e['exp_id']:
            raise ValueError(f'评价身份冲突：{path}')
        values = data.get('results') or {}
        bbox = values.get('bbox', values) if isinstance(values, dict) else {}
        if isinstance(bbox, dict) and 'AP' in bbox:
            e['evaluations'].append({'path': rel(path.parent, root), 'metrics': ap_values(bbox, 100), 'basis': 'native_eval_only'})
    for path in sorted(run.glob('evaluations/*/evaluation.json')):
        evaluation = read(path)
        if evaluation.get('experiment_id') != e['exp_id']:
            raise ValueError(f'评价身份冲突：{path}')
        report = path.parent / 'report/metrics.json'
        if evaluation.get('status') == 'completed' and report.is_file():
            data = read(report)
            overall = next((r for r in data.get('rows', []) if (r.get('group'), r.get('class'), r.get('operating_point')) == ('overall', 'all', 'f1')), None)
            if overall:
                e['evaluations'].append({'path': rel(path.parent, root), 'metrics': {k: overall[k] for k in ('AP', 'AP50', 'AP75', 'Pd', 'F1') if k in overall}})
    return e


def apply_fixed(e, model, root):
    training = model['training']
    e.update(status=training['status'], dataset='lpi', model=model['label'])
    if e['parameters']['count'] is not None and e['parameters']['count'] != model['parameters']:
        raise ValueError(f"固定批次参数与运行证据冲突：{e['exp_id']}")
    e['parameters'] = {'count': model['parameters'], 'basis': 'model.parameters_before_fusion_including_frozen_excluding_buffers'}
    e['budget'].update(batch=model['batch'], epochs=200)
    e['metrics']['native_val'] = {'best': training['best'], 'final': training['final']}
    row = next(r for r in model['rows'] if (r['group'], r['class'], r['operating_point']) == ('overall', 'all', 'f1'))
    fp, tp = row['FP_obj'], row['TP_obj']
    e['metrics']['unified_test'] = {**{k: row[k] for k in ('AP', 'AP50', 'AP75', 'Pd', 'F1')},
                                  'Precision': tp / (tp + fp), 'operating_point': 'f1',
                                  'evaluation': str(Path(e['run_dir'] or model['run']) / 'evaluations' / Path(model['evaluation']).name),
                                  'source': PRIMARY, 'primary': True}
    e['metrics']['background'] = model['background']
    git = training.get('execution', {}).get('git', {})
    if git and e['git_commit'] is None:
        e.update(git_commit=git.get('commit'), dirty=git.get('dirty'), workspace_status=git.get('status'))
    e['source_snapshot'] = e['source_snapshot'] or compact_snapshot(model.get('source_snapshot'), root)
    if e['run_dir'] is None:
        e['run_dir'] = model['run']
    if e['source_snapshot'] and e['source_snapshot'].get('directory'):
        directory = Path(e['source_snapshot']['directory'])
        suffix = directory.parts[directory.parts.index('source_snapshots'):] if 'source_snapshots' in directory.parts else None
        if suffix and (root / e['run_dir'] / Path(*suffix)).is_dir():
            e['source_snapshot']['directory'] = str(Path(e['run_dir']) / Path(*suffix))
    e['evidence']['sources'] = sorted(set(e['evidence']['sources'] + [PRIMARY]))


def collect(root=ROOT, previous=None):
    root = Path(root).resolve()
    old = {e['exp_id']: e for e in (previous or {}).get('experiments', [])}
    if len(old) != len((previous or {}).get('experiments', [])):
        raise ValueError('旧索引包含重复 ID')
    entries = deepcopy(old)
    for identity, cfg in config_entries(root).items():
        if identity not in entries:
            entries[identity] = cfg
        else:
            entries[identity]['config'] = cfg['config']
            if entries[identity]['status'] == 'planned':
                for key in ('model', 'dataset', 'seed', 'budget', 'run_dir'):
                    entries[identity][key] = cfg[key]
    fixed_file = root / PRIMARY
    fixed_data = read(fixed_file) if fixed_file.is_file() else None
    fixed = {m['id']: m for m in fixed_data['models']} if fixed_data else {}
    if fixed_data and (len(fixed) != len(fixed_data['models']) or set(fixed) != {
            'lpi-000', 'lpi-001', 'lpi-002', 'yolo-lpi-001', 'yolo-lpi-002', 'yolo-lpi-003'}):
        raise ValueError('固定六模型批次的实验 ID 不完整或重复')
    runs = run_directories(root)
    for identity, run in runs.items():
        base = entries.get(identity, empty_entry(identity))
        if (base.get('evidence', {}).get('signature') != signature(run)
                or base.get('evidence', {}).get('extractor_version') != 4
                or base.get('run_dir') != rel(run, root)):
            entries[identity] = run_entry(run, base, root, fixed.get(identity))
    # Preserve documented historical observations even when their raw run is unavailable.
    archive = root / 'docs/archive/20261119/docs/实验日志.md'
    if archive.is_file():
        if 'lpi-test-009' not in runs and 'lpi-test-009' not in entries:
            e = empty_entry('lpi-test-009')
            e.update(status='completed', dataset='lpi', model='R50', source_experiment='lpi-000',
                     run_dir='runs/lpi/lpi-test-009__img640-short-smoke')
            e['timing'] = {'seconds': 113.42, 'basis': 'historical_smoke_end_to_end'}
            e['evidence']['sources'] = [rel(archive, root)]
            e['limitations'] = ['历史日志记载完成；本机运行目录缺失，不能重新核验。']
            entries[e['exp_id']] = e
        # Existing SAR tables explicitly report trainable counts, separately from legacy state_dict counts.
        for line in archive.read_text().splitlines():
            if not line.startswith('|'):
                continue
            cols = [x.strip().strip('`') for x in line.split('|')[1:-1]]
            if not cols or cols[0] not in entries or not cols[0].startswith('sar-'):
                continue
            counts = [int(c.replace(',', '')) for c in cols[1:] if re.fullmatch(r'\d{1,3}(?:,\d{3}){2,}', c)]
            if counts:
                entries[cols[0]]['parameters'] = {'count': counts[0], 'basis': 'reported_trainable_parameters', 'source': rel(archive, root)}
            elif entries[cols[0]]['parameters']['count'] is None and 'million_recorded' not in entries[cols[0]]['parameters']:
                million = next((float(c.rstrip('M')) for c in cols[1:] if re.fullmatch(r'\d+\.\d+M', c)), None)
                if million is not None:
                    entries[cols[0]]['parameters'] = {'count': None, 'million_recorded': million, 'basis': 'historical_rounded_million_not_recomputed', 'source': rel(archive, root)}
    for identity, model in fixed.items():
        e = entries.setdefault(identity, empty_entry(identity))
        if e['run_dir'] is None:
            e['run_dir'] = model['run']
        apply_fixed(e, model, root)
    for identity, e in entries.items():
        if e['kind'] == 'profile' and e.get('profile', {}).get('source_experiment') in entries:
            e['source_experiment'] = e['profile']['source_experiment']
            e['model'] = entries[e['source_experiment']]['model']
        e.setdefault('workspace_status', None)
        run_exists = identity in runs
        e['evidence']['checkpoint_exists'] = {key: (root / value).is_file() if value else False
                                                for key, value in e['checkpoints'].items()}
        e['evidence']['run_dir_exists'] = run_exists
        if run_exists:
            e['evidence']['availability'] = 'available'
        else:
            e['evidence']['availability'] = 'partial' if e['metrics']['unified_test'] or e['metrics']['native_val']['final'] else 'missing'
        e['limitations'] = [v for v in e['limitations'] if v not in (
            '原始记录未提供 git_commit，不能用当前 HEAD 补填。', '原始记录缺少可统一换算的耗时。')]
        if e['git_commit'] is None:
            missing = '原始记录未提供 git_commit，不能用当前 HEAD 补填。'
            if missing not in e['limitations']:
                e['limitations'].append(missing)
        if e['timing']['seconds'] is None:
            missing = '原始记录缺少可统一换算的耗时。'
            if missing not in e['limitations']:
                e['limitations'].append(missing)
        e['missing_fields'] = {key: reason for key, value, reason in (
            ('git_commit', e['git_commit'], '历史执行未记录，不以当前 HEAD 补造'),
            ('source_snapshot', e['source_snapshot'], '记录未提供源码快照'),
            ('config', e['config'], '缺少冻结配置；容量探针的变更见 profile.trials'),
            ('model', e['model'], '缺少可识别模型配置或固定报告'),
            ('seed', e['seed'], '缺少冻结配置或元数据'),
            ('parameters.count', e['parameters']['count'], '缺少可核验的精确计数；若有历史四舍五入值则单独保留'),
            ('timing.seconds', e['timing']['seconds'], '缺少完整可换算的计时证据'),
            ('metrics.unified_test', e['metrics']['unified_test'], '无固定统一 test 评价；其他评价见 evaluations'),
        ) if value is None}
        if any(r and any(r.get(k) is None for k in AP_KEYS if k in r) for r in e['metrics']['native_val'].values()):
            e['missing_fields']['metrics.native_val.undefined_AP'] = 'COCOeval 无有效目标的分组返回负值，索引以 null 表示'
    result = {'schema_version': 1, 'units': 'AP/Pd/Pfa/Precision/F1 in [0,1]; time in seconds',
              'primary_comparison': {'source': PRIMARY, 'experiments': sorted(fixed)} if fixed else (previous or {}).get('primary_comparison'),
              'experiments': [entries[k] for k in sorted(entries)]}
    # 辅助研究使用独立数据和冻结检测器，保留独立索引，不参加正式排名。
    studies = dict((previous or {}).get('auxiliary_studies', {}))
    for path in sorted((root / 'docs/reports').glob('*/study.json')):
        studies[path.parent.name] = rel(path, root)
    if studies:
        result['auxiliary_studies'] = studies
    validate(result)
    return result


def validate(data):
    seen = set()
    for e in data['experiments']:
        if e['exp_id'] in seen or not ID.fullmatch(e['exp_id']):
            raise ValueError('无效或重复实验 ID')
        seen.add(e['exp_id'])
        for row in [e['metrics']['native_val']['best'], e['metrics']['native_val']['final'], e['metrics']['unified_test']]:
            for key in (*AP_KEYS, 'Pd', 'F1', 'Precision'):
                if row and key in row and row[key] is not None and not 0 <= row[key] <= 1:
                    raise ValueError(f"{e['exp_id']} 的 {key} 不在 [0,1]")


def refresh(root=ROOT):
    root = Path(root).resolve()
    cache = root / '.cache'
    cache.mkdir(exist_ok=True)
    with (cache / 'experiment_summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / 'summary.json'
        old = read(path) if path.is_file() else None
        result = collect(root, old)
        descriptor, name = tempfile.mkstemp(prefix='.summary-', suffix='.json', dir=root)
        try:
            with os.fdopen(descriptor, 'w') as handle:
                json.dump(result, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                handle.write('\n')
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
        return result


def safe_refresh(root=ROOT):
    try:
        refresh(root)
        return True
    except Exception as error:
        warnings.warn(f'实验索引未更新，原索引保留；实验状态不受影响：{error}', RuntimeWarning)
        return False


def table(data):
    rows = ['| 实验 ID | 模型 | 参数量 | test AP / % | Pd / % | F1 / % |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for e in data['experiments']:
        m = e['metrics']['unified_test']
        if m and m.get('primary'):
            rows.append(f"| {e['exp_id']} | {e['model']} | {e['parameters']['count']:,} | {m['AP']*100:.4f} | {m['Pd']*100:.4f} | {m['F1']*100:.4f} |")
    return '\n'.join(rows)


def update_docs(data, root=ROOT):
    documents = [Path(root) / name for name in ('README.md', 'docs/实验日志.md')]
    updates = []
    for path in documents:
        content = path.read_text()
        if content.count(BLOCK_START) != 1 or content.count(BLOCK_END) != 1:
            raise ValueError(f'缺少或重复自动表格标记：{path}')
        start, end = content.index(BLOCK_START) + len(BLOCK_START), content.index(BLOCK_END)
        if start > end:
            raise ValueError(f'自动表格标记顺序错误：{path}')
        updates.append((path, content[:start] + '\n\n' + table(data) + '\n\n' + content[end:]))
    for path, content in updates:
        path.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--refresh', action='store_true')
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--update-docs', action='store_true')
    args = parser.parse_args()
    if args.refresh:
        data = refresh()
    else:
        data = read(ROOT / 'summary.json')
        validate(data)
        if args.check and collect(ROOT, data) != data:
            raise SystemExit('索引与现有证据不一致，请执行 --refresh')
        if args.update_docs:
            update_docs(data)
    print(f"实验索引：{len(data['experiments'])} 项；{'只读检查通过' if args.check else '已更新'}")


if __name__ == '__main__':
    main()
