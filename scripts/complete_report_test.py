"""Complete the report's fixed-run test inventory without training or selection on test."""
from pathlib import Path
import csv
import hashlib
import json
import time

import joblib
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits

from nail_nir.baseline import feature_matrix, measure, write_predictions
from nail_nir.data import LABELS, load_split
from nail_nir.models import build_model
from nail_nir.train import NailDataset, run_epoch

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / 'artifacts/windows_export_2026-12-03'
OUT = ROOT / 'artifacts/report_revision_2026-12-09'
SPLIT = EXPORT / 'data/splits/split.csv'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_predictions(path, rows, expected):
    with path.open(encoding='utf-8-sig', newline='') as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == len(rows)
    by_path = {r['path']: r for r in saved}
    assert len(by_path) == len(rows)
    predictions = []
    for row in rows:
        item = by_path[row['path']]
        assert all(item[k] == row[k] for k in ('label', 'source_id'))
        predictions.append(item['prediction'])
    metrics = measure([r['label'] for r in rows], np.asarray(predictions))
    for key in ('accuracy', 'macro_f1', 'macro_recall'):
        assert abs(metrics[key] - expected[key]) < 1e-12, (path, key)
    assert metrics['confusion_matrix'] == expected['confusion_matrix']
    return metrics, predictions


def main():
    torch.set_num_threads(2)
    partitions = load_split(SPLIT)
    local = load_split(ROOT / 'data/splits/split.csv')
    assert partitions == local, 'Split contents differ beyond line endings'
    rows = partitions['test']
    assert len(rows) == len({r['source_id'] for r in rows}) == 201
    split_hash = sha(SPLIT)
    assert split_hash == 'd395f9f5a857b5a406e841eb9126834e1d4ab1158552e5c0e7ff594d07326a79'
    roots = [EXPORT / 'artifacts/neural', EXPORT / 'artifacts/regularization_study', ROOT / 'artifacts/followup_2026-12-09/neural']
    inventory = []
    for folder in roots:
        for checkpoint in sorted(folder.rglob('best.pt')):
            s = read(checkpoint.with_name('summary.json'))
            config = s.get('config') or OmegaConf.to_container(OmegaConf.load(checkpoint.parent / '.hydra/config.yaml'), resolve=True)
            assert s['split_sha256'] == split_hash and not s['smoke']
            val_path = checkpoint.parent / 'validation_predictions.csv'
            if not val_path.exists():
                val_path = checkpoint.parent / 'predictions_validation.csv'
            if val_path.exists():
                check_predictions(val_path, partitions['validation'], s['best_validation_metrics'])
            inventory.append(dict(id=f'N{len(inventory)+1:02}', checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint), model=s['model'], trial=s['trial'], best_epoch=s['best_epoch'], validation=s['best_validation_metrics'], config=config))
    assert len(inventory) == 16
    selected = {}
    for run in inventory:
        if run['model'] not in selected or run['validation']['macro_f1'] > selected[run['model']]['validation']['macro_f1']:
            selected[run['model']] = run
    svm_dir = ROOT / 'artifacts/followup_2026-12-09/svm'
    grid = read(svm_dir / 'grid_metrics.json')
    assert grid['split_sha256'] == sha(ROOT / 'data/splits/split.csv')
    selection = {'criterion': 'maximum validation macro-F1; exact ties keep earliest run', 'selected_neural_ids': {m:r['id'] for m,r in selected.items()}, 'svm': grid['best'], 'svm_sha256': sha(svm_dir / 'model.joblib'), 'split_sha256': split_hash, 'inventory': inventory, 'note': 'Frozen before this completion pass. Earlier test results were already inspected; this is exploratory reuse of the same holdout.'}
    freeze_path = OUT / 'selection_before_test.json'
    if freeze_path.exists():
        assert read(freeze_path) == selection
    else:
        save(freeze_path, selection)
    print('Selection frozen:', selection['selected_neural_ids'], flush=True)
    results = []
    for run in inventory:
        started = time.monotonic()
        checkpoint = ROOT / run['checkpoint']
        target = OUT / run['id']
        existing = checkpoint.parent / 'evaluation_test'
        if not (existing / 'metrics.json').exists() and (target / 'metrics.json').exists():
            existing = target
        if (existing / 'metrics.json').exists():
            old = read(existing / 'metrics.json')
            metrics, predictions = check_predictions(existing / 'predictions.csv', rows, old)
            origin = str(existing.relative_to(ROOT))
        else:
            c = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert c['split_sha256'] == split_hash and c['labels'] == list(LABELS)
            assert c['epoch'] == run['best_epoch'] and c['model_name'] == run['model']
            model = build_model(c['model_name'], len(LABELS), pretrained=False)
            model.load_state_dict(c['state_dict'])
            loader = DataLoader(NailDataset(rows, ROOT/'data/raw', c['preprocessing'], training=False), batch_size=8, shuffle=False, num_workers=0)
            loss, truth, pred = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), torch.device('cpu'), None, None, False, 0)
            assert [LABELS[i] for i in truth] == [r['label'] for r in rows]
            predictions = [LABELS[i] for i in pred]
            metrics = measure([r['label'] for r in rows], np.asarray(predictions))
            metrics['loss'] = loss
            origin = 'new inference on saved checkpoint'
            del c, model, loader
        metrics.update(partition='test', checkpoint=run['checkpoint'], checkpoint_sha256=run['checkpoint_sha256'], checkpoint_epoch=run['best_epoch'], split_sha256=split_hash)
        save(target/'metrics.json', metrics)
        write_predictions(target/'predictions.csv', rows, np.asarray(predictions))
        results.append({**run, 'test': metrics, 'test_origin': origin})
        print(run['id'], run['trial'], f"test F1={metrics['macro_f1']:.6f}", origin, f'{time.monotonic()-started:.1f}s', flush=True)
        save(OUT/'neural_results.json', results)
    classical = []
    for name in ('dummy', 'hog_lbp_hsv_svm'):
        directory = EXPORT / 'artifacts/baseline' / name
        metrics, predictions = check_predictions(directory/'test_predictions.csv', rows, read(directory/'test_metrics.json'))
        target = OUT / name
        save(target/'metrics.json', metrics)
        write_predictions(target/'predictions.csv', rows, np.asarray(predictions))
        classical.append(dict(id=name, test=metrics, origin=str(directory.relative_to(ROOT))))
    model = joblib.load(svm_dir/'model.joblib')
    validation_features = np.load(svm_dir/'validation_features.npz')['features']
    val_prediction = model.predict(validation_features)
    assert abs(measure([r['label'] for r in partitions['validation']], val_prediction)['macro_f1'] - grid['best']['metrics']['macro_f1']) < 1e-12
    prediction = model.predict(feature_matrix(rows, ROOT/'data/raw'))
    metrics = measure([r['label'] for r in rows], prediction)
    metrics.update(partition='test', split_sha256=split_hash, model_sha256=selection['svm_sha256'])
    save(OUT/'svm_tuned/metrics.json', metrics)
    write_predictions(OUT/'svm_tuned/predictions.csv', rows, prediction)
    classical.append(dict(id='svm_tuned', validation=grid['best']['metrics'], test=metrics, parameters={'C':10,'gamma':'scale'}))
    save(OUT/'classical_results.json', classical)
    save(OUT/'completion.json', {'neural_runs':len(results), 'classical_models':len(classical), 'test_sources':201, 'selected_neural_ids':selection['selected_neural_ids'], 'training_performed':False})
    print('COMPLETE: 16 neural checkpoints + Dummy + initial SVM + tuned SVM.', flush=True)
    print('Tuned SVM:', metrics, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
