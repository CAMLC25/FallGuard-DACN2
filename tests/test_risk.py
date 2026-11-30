import json
from pathlib import Path
import pytest
from fallguard.risk import read_data,predict


def test_actual_schema_censoring_and_fold_disjointness():
    data=Path('data/alabiad/data_JMIR_Paper_2023-1.tab')
    if not data.exists(): pytest.skip('Public dataset not downloaded')
    x,y,groups,audit=read_data(data)
    assert list(x.columns)==['Cadence','Cov_stridetime']
    assert len(x)==249 and audit['excluded_incomplete_followup_or_label']==26
    report=Path('checkpoints/risk/report.json')
    if report.exists():
        folds=json.loads(report.read_text())['folds']
        held=[]
        for fold in folds:
            assert not set(fold['train_people']) & set(fold['validation_people'])
            held.extend(fold['validation_people'])
        assert len(held)==len(set(held))==249


def test_risk_units_and_research_domain():
    path=Path('checkpoints/risk/logistic.joblib')
    if not path.exists(): pytest.skip('Research model not trained')
    with pytest.raises(ValueError): predict(path,108,3,cv_unit='ratio')
    with pytest.raises(ValueError): predict(path,108,.03)
    assert 0<predict(path,108,3)<1
