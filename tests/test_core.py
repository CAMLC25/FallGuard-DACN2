import importlib.util
from pathlib import Path
import numpy as np
import pytest
from fallguard.features import normalize_window
from fallguard.gait import GaitSession, summarize, compare_contacts
from fallguard.prepare import resources, subject


def test_normalizer_matches_bundled_model_contract():
    path=Path('reference/Project-monitoring-model/src/temporal/sequence_features.py')
    spec=importlib.util.spec_from_file_location('upstream_features',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rng=np.random.default_rng(32)
    for length in (1,12,30,45):
        raw=rng.uniform(0,600,(length,17,3)).astype(np.float32)
        raw[...,2]=rng.uniform(0,1,(length,17))
        np.testing.assert_allclose(normalize_window(raw),module.build_model_sequence(raw,30),rtol=1e-6,atol=1e-6)
    raw=np.zeros((30,17,3),np.float32)
    assert not normalize_window(raw).any()


def test_stride_same_foot_and_missing_data():
    contacts=[('L' if i%2==0 else 'R', i*.5) for i in range(12)]
    result=summarize(contacts,6)
    assert result['cadence']==120
    assert result['valid_strides']==10
    assert result['stride_cv_percent']==0
    missing=summarize(contacts[:3],6)
    assert missing['cadence'] is None and missing['stride_cv_percent'] is None
    assert summarize(contacts,6,.5)['status']=='Chưa đủ dữ liệu'
    matched = compare_contacts(contacts, contacts)
    assert matched['timing_mae_seconds'] == 0
    assert matched['matched_strides'] == 10
    assert matched['stride_time_mae_seconds'] == 0


def test_gait_withholds_metrics_when_contacts_are_repeatedly_too_close():
    contacts = [(foot, offset + i*.6) for i in range(4) for foot, offset in (('L', 0), ('R', .1))]
    result = summarize(contacts, 2.4)
    assert result['status'] == 'Mốc bước không ổn định'
    assert result['steps'] == 8 and result['closely_spaced_steps'] == 4
    assert result['cadence'] is None and result['stride_cv_percent'] is None


def test_gait_detects_alternating_advancing_feet_and_ignores_stationary_ankle_motion():
    walking = GaitSession(1, 1, 0.)
    seated = GaitSession(1, 1, 0.)
    for t in np.arange(121)/30:
        pose = np.ones((17, 3))
        pose[[5, 6], :2] = (20*t, 20)
        pose[[11, 12], :2] = (20*t, 60)
        stride = 14*np.cos(2*np.pi*(t-.25))
        pose[[15, 16], :2] = [(20*t+stride, 110), (20*t-stride, 110)]
        walking.observe(t, pose)
        pose[:, 0] -= 20*t
        seated.observe(t, pose)

    contacts = walking.finish(4.)['contacts']
    assert [foot for foot, _ in contacts] == list('LRLRLRLR')
    np.testing.assert_allclose([t for _, t in contacts], np.arange(.25, 4., .5), atol=.07)
    assert seated.finish(4.)['contacts'] == []


def test_resource_guard_before_pickle(tmp_path):
    report=resources(10**15,tmp_path)
    assert not report['ram_ok'] and not report['disk_ok']
    assert subject('S001C001P032R001A043')==32
    with pytest.raises(ValueError): subject('not-ntu')
