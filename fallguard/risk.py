"""Al Abiad two-feature Logistic Regression, CPU, nested subject-level OOF evaluation."""
import argparse
import csv
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .common import save_json, sha256

FEATURES = ['Cadence', 'Cov_stridetime']
UNITS = {'Cadence': 'steps/min', 'Cov_stridetime': '%'}


def read_data(path):
    # Dataverse's tab export contains ONE quoted semicolon-delimited field per row.
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    if len(rows[0]) == 1 and ';' in rows[0][0]:
        rows = [r[0].split(';') for r in rows]
    frame = pd.DataFrame(rows[1:], columns=rows[0]).apply(pd.to_numeric, errors='raise')
    required = FEATURES + ['nb_falls', 'follow_up']
    if not set(required) <= set(frame):
        raise ValueError('Dataset does not match inspected Al Abiad schema')
    if frame.duplicated().any():
        raise ValueError('Duplicate participant rows: inspect before training')
    if ((frame['nb_falls'].dropna() < 0) | (frame['nb_falls'].dropna() % 1 != 0)).any():
        raise ValueError('Invalid count label')
    audit = {'input_rows': len(frame), 'missing': frame.isna().sum().to_dict(), 'duplicate_rows': 0,
             'participant_id': 'No ID column in release. Stable source row index used ONLY because release is one aggregated row per person; no invented source ID.',
             'followup_rule': 'Complete 365-day follow-up only, excluding ALL shorter follow-up rows (including positive); possible selection bias.',
             'units': UNITS, 'features': FEATURES}
    keep = frame['follow_up'].eq(365) & frame['nb_falls'].notna()
    selected = frame.loc[keep].copy()
    audit['excluded_incomplete_followup_or_label'] = int((~keep).sum())
    groups = selected.index.to_numpy() + 1
    x = selected[FEATURES]
    if x.isna().all(1).any():
        raise ValueError('Rows with no usable gait features require explicit cohort review')
    y = (selected['nb_falls'] >= 1).astype(int).to_numpy()
    audit['included_people'] = len(selected)
    audit['class_counts'] = {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    return x, y, groups, audit


def pipeline():
    return Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler()),
                     ('lr', LogisticRegression(max_iter=2000, solver='lbfgs', random_state=42))])


def metric(y, p):
    return {'roc_auc': float(roc_auc_score(y, p)), 'brier': float(brier_score_loss(y, p))}


def train(path, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    x, y, groups, audit = read_data(path)
    oof, baseline, fold_ids, folds = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y), dtype=int), []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for i, (tr, va) in enumerate(outer.split(x, y, groups)):
        if set(groups[tr]) & set(groups[va]):
            raise ValueError('Participant leakage')
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=100+i)
        search = GridSearchCV(pipeline(), {'lr__C': [.01, .1, 1., 10.]}, cv=inner,
                              scoring='neg_brier_score', n_jobs=1, error_score='raise')
        search.fit(x.iloc[tr], y[tr], groups=groups[tr])
        oof[va] = search.predict_proba(x.iloc[va])[:, 1]
        baseline[va] = y[tr].mean()
        fold_ids[va] = i
        folds.append({'fold': i, 'train_people': groups[tr].tolist(), 'validation_people': groups[va].tolist(),
                      'best_C': search.best_params_['lr__C'], 'train_prevalence': float(y[tr].mean())})
    # Retune on all data only for the final artifact; its fitted scores are not the evaluation.
    final = GridSearchCV(pipeline(), {'lr__C': [.01, .1, 1., 10.]}, cv=outer, scoring='neg_brier_score', n_jobs=1)
    final.fit(x, y, groups=groups)
    observed, predicted = calibration_curve(y, oof, n_bins=5, strategy='quantile')
    report = {'source_doi': '10.57745/NTQLDA', 'source_sha256': sha256(path), 'source_file': str(path),
              'seed': 42, 'model': 'two-feature LogisticRegression; differs from author negative-binomial model',
              'target': 'at least one fall over 365 days after week-long wearable measurement',
              'audit': audit, 'logistic_oof': metric(y, oof), 'prevalence_baseline_oof': metric(y, baseline),
              'calibration': [{'mean_prediction': float(a), 'observed_fraction': float(b)} for a,b in zip(predicted, observed)],
              'folds': folds, 'final_C': final.best_params_['lr__C'], 'cpu_only': True,
              'camera_probability_supported': False,
              'training_bounds': {f: [float(x[f].min()), float(x[f].max())] for f in FEATURES}}
    pd.DataFrame({'source_row': groups, 'fold': fold_ids, 'label': y, 'probability': oof, 'baseline': baseline}).to_csv(out/'oof.csv', index=False)
    joblib.dump({'pipeline': final.best_estimator_, 'features': FEATURES, 'units': UNITS,
                 'source_sha256': report['source_sha256'], 'bounds': report['training_bounds']}, out/'logistic.joblib')
    save_json(out/'report.json', report)
    print(json.dumps({k: report[k] for k in ['audit', 'logistic_oof', 'prevalence_baseline_oof']}, indent=2))


def predict(model_path, cadence, cv, cadence_unit='steps/min', cv_unit='%'):
    artifact = joblib.load(model_path)
    values = {'Cadence': cadence, 'Cov_stridetime': cv}
    if artifact['units'] != {'Cadence': cadence_unit, 'Cov_stridetime': cv_unit}:
        raise ValueError('Wrong units: Cadence steps/min, Cov_stridetime percent')
    for key, value in values.items():
        lo, hi = artifact['bounds'][key]
        if not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key} outside observed research range [{lo}, {hi}]')
    return float(artifact['pipeline'].predict_proba(pd.DataFrame([values]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train'); t.add_argument('--data', default='data/alabiad/data_JMIR_Paper_2023-1.tab'); t.add_argument('--out', default='checkpoints/risk')
    e = sub.add_parser('evaluate'); e.add_argument('--out', default='checkpoints/risk')
    p = sub.add_parser('predict'); p.add_argument('--model', default='checkpoints/risk/logistic.joblib'); p.add_argument('--cadence', type=float, required=True); p.add_argument('--cv-percent', type=float, required=True)
    args = ap.parse_args()
    if args.cmd == 'train':
        train(args.data, args.out)
    elif args.cmd == 'evaluate':
        d = pd.read_csv(Path(args.out)/'oof.csv')
        print(json.dumps({'logistic': metric(d.label, d.probability), 'baseline': metric(d.label, d.baseline)}, indent=2))
    else:
        print(json.dumps({'research_probability': predict(args.model, args.cadence, args.cv_percent), 'domain': 'week-long wearable aggregates only'}))


if __name__ == '__main__':
    main()
