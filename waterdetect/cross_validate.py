"""Nested event-grouped CV on non-India development data; preserves saved models."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from .core import (MODEL_COLUMNS, confusion, load_inputs, load_reference, metrics,
                   predict_scores, select_threshold)
from .pipeline import save_json


def fold_plan(records, excluded_events, outer_folds=5, inner_folds=2):
    """Split whole events using chip counts, without inspecting outcome labels."""
    records = sorted([r for r in records if r['event'] not in excluded_events],
                     key=lambda r: r['chip_id'])
    if len({r['chip_id'] for r in records}) != len(records):
        raise ValueError('Duplicate chip IDs')
    groups = np.array([r['event'] for r in records])
    if len(set(groups)) < outer_folds:
        raise ValueError('Too few events for the requested outer folds')
    plan = []
    for number, (train, test) in enumerate(GroupKFold(outer_folds).split(groups, groups=groups), 1):
        inner = []
        for fit, tune in GroupKFold(inner_folds).split(train, groups=groups[train]):
            inner.append({'fit_events': sorted(set(groups[train[fit]])),
                          'tune_events': sorted(set(groups[train[tune]]))})
        plan.append({'fold': number, 'train_events': sorted(set(groups[train])),
                     'test_events': sorted(set(groups[test])),
                     'train_tiles': len(train), 'test_tiles': len(test), 'inner': inner})
    return records, plan


def sample_development(records, config):
    xs, ys, ws, events = [], [], [], []
    cap = config['training_pixels_per_class_per_chip']
    for i, r in enumerate(records):
        seed = int.from_bytes(hashlib.sha256(r['chip_id'].encode()).digest()[:4], 'little')
        rng = np.random.default_rng(config['seed'] + seed)
        f, valid, profile, _ = load_inputs(r['s1'], r['s2'])
        y = load_reference(r['label'], profile)
        for cls in [0, 1]:
            loc = np.flatnonzero((valid & (y == cls)).ravel())
            if not len(loc):
                continue
            n = min(cap, len(loc))
            ids = rng.choice(loc, n, replace=False)
            xs.append(f.reshape(-1, f.shape[-1])[ids])
            ys.append(np.full(n, cls, np.uint8))
            ws.append(np.full(n, len(loc) / n, np.float64))
            events.extend([r['event']] * n)
        if (i + 1) % 50 == 0 or i + 1 == len(records):
            print(f'Sampled {i + 1}/{len(records)} development chips', flush=True)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), np.array(events)


def fit_rf(x, y, w, cols, mask, config):
    model = RandomForestClassifier(**config['random_forest'])
    weight = w[mask]
    model.fit(x[mask][:, cols], y[mask], sample_weight=weight / weight.mean())
    return model


def run(config, manifest, output):
    start = time.time()
    records, plan = fold_plan(manifest, config['test_events'])
    save_json(output / 'protocol.json', {
        'design': '5 outer event-grouped folds, 2 inner event-grouped folds',
        'excluded_events': config['test_events'], 'development_tiles': len(records),
        'hyperparameters': config['random_forest'], 'seed': config['seed'],
        'sampling_cap_per_class_per_tile': config['training_pixels_per_class_per_chip'],
        'threshold_grid': config['probability_threshold_grid'],
        'threshold_objective': 'pooled inverse-sampling-weighted inner out-of-fold water F1',
        'outer_scoring': 'all jointly input-valid and reference-valid pixels',
        'folds': plan,
        'manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    x, y, w, events = sample_development(records, config)
    save_json(output / 'sampling.json', {'rows': len(y), 'water_rows': int(y.sum()),
                                        'represented_pixels': float(w.sum())})
    names = list(MODEL_COLUMNS) + ['mndwi_threshold', 'vh_threshold']
    folds, event_rows = [], []
    for fold in plan:
        print(f'Outer fold {fold["fold"]}: test {fold["test_events"]}', flush=True)
        outer_train = np.isin(events, fold['train_events'])
        selections, models, inner_f1 = {}, {}, {}
        for name, cols in MODEL_COLUMNS.items():
            score = np.full(len(y), np.nan, np.float32)
            for inner in fold['inner']:
                fit = np.isin(events, inner['fit_events'])
                tune = np.isin(events, inner['tune_events'])
                model = fit_rf(x, y, w, cols, fit, config)
                score[tune] = model.predict_proba(x[tune][:, cols])[:, 1]
            assert np.isfinite(score[outer_train]).all()
            threshold, grid = select_threshold(score[outer_train], y[outer_train], w[outer_train],
                                               config['probability_threshold_grid'])
            inner_f1[name] = max(row['f1'] or 0 for row in grid)
            selections[name] = {'threshold': threshold, 'inner_f1': inner_f1[name]}
            models[name] = {'model': fit_rf(x, y, w, cols, outer_train, config),
                            'columns': cols, 'threshold': threshold}
            print(f'  {name}: inner F1 {inner_f1[name]:.4f}, threshold {threshold}', flush=True)
        for name, col, candidates, direction in [
                ('mndwi_threshold', 10, np.linspace(-.5, .5, 101), 'greater'),
                ('vh_threshold', 1, np.linspace(-35, -5, 121), 'less')]:
            threshold, _ = select_threshold(x[outer_train, col], y[outer_train], w[outer_train],
                                             candidates, direction=direction)
            selections[name] = {'threshold': threshold}
        chosen = max(inner_f1, key=inner_f1.get)
        by_event = {event: {name: np.zeros(4, np.int64) for name in names}
                    for event in fold['test_events']}
        for r in records:
            if r['event'] not in fold['test_events']:
                continue
            f, valid, profile, _ = load_inputs(r['s1'], r['s2'])
            truth = load_reference(r['label'], profile)
            score_valid = valid & np.isin(truth, [0, 1])
            for name in names:
                threshold = selections[name]['threshold']
                if name == 'mndwi_threshold':
                    pred = f[:, :, 10] >= threshold
                elif name == 'vh_threshold':
                    pred = f[:, :, 1] <= threshold
                else:
                    pred = predict_scores(models[name], f, valid, config['prediction_chunk_pixels']) >= threshold
                by_event[r['event']][name] += confusion(truth[score_valid], pred[score_valid]).astype(np.int64)
        pooled = {name: metrics(sum((v[name] for v in by_event.values()), np.zeros(4, np.int64)))
                  for name in names}
        folds.append({**fold, 'selected_model': chosen, 'selections': selections,
                      'models': pooled, 'nested_selected': pooled[chosen]})
        for event, counts in by_event.items():
            ms = {name: metrics(c) for name, c in counts.items()}
            event_rows.append({'event': event, 'fold': fold['fold'], 'selected_model': chosen,
                               'models': ms, 'nested_selected': ms[chosen]})
        save_json(output / 'fold_results.json', folds)
        save_json(output / 'event_results.json', event_rows)
        print(f'Completed fold {fold["fold"]}', flush=True)
    summary = {'completed_outer_folds': len(folds), 'development_events': len(event_rows),
               'development_tiles': len(records), 'excluded_events': config['test_events'],
               'test_labels_used': False, 'original_models_modified': False, 'models': {}}
    for name in names + ['nested_selected']:
        rows = [r[name] if name == 'nested_selected' else r['models'][name] for r in event_rows]
        counts = np.sum([[r[k] for k in ['tn', 'fp', 'fn', 'tp']] for r in rows], axis=0)
        stats = {'pooled': metrics(counts), 'event_macro': {}}
        for metric in ['f1', 'iou', 'accuracy', 'precision', 'recall']:
            vals = np.array([r[metric] for r in rows if r[metric] is not None])
            stats['event_macro'][metric] = {'mean': float(vals.mean()), 'sd': float(vals.std(ddof=1)),
                                            'min': float(vals.min()), 'max': float(vals.max()),
                                            'events': len(vals)}
        summary['models'][name] = stats
    summary['elapsed_seconds'] = time.time() - start
    save_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/phase1.json')
    parser.add_argument('--output', default='results/cross_validation')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    manifest = json.loads((Path(config['output_root']) / 'manifest.json').read_text())
    run(config, manifest, Path(args.output))


if __name__ == '__main__':
    main()
