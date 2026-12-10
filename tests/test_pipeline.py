import numpy as np
import pandas as pd
import pytest
from mineral import load_csv, simulate, split_specimens, models, temperature, conformal_quantile

@pytest.fixture
def csv(tmp_path):
    path = tmp_path/'data.csv'
    simulate(path)
    return path

def test_valid(csv):
    df, w, X = load_csv(csv)
    assert X.shape == (576, 211) and len(w) == 211

@pytest.mark.parametrize('fault', ['missing_id', 'missing_label', 'nan', 'infinity', 'negative', 'above_one', 'duplicate', 'conflict', 'descending', 'nonnumeric', 'few_bands', 'blank'])
def test_rejects_bad_csv(csv, fault):
    d = pd.read_csv(csv)
    if fault == 'missing_id': d = d.drop(columns='specimen_id')
    if fault == 'missing_label': d = d.drop(columns='mineral')
    if fault == 'nan': d.iloc[0, 2] = np.nan
    if fault == 'infinity': d.iloc[0, 2] = np.inf
    if fault == 'negative': d.iloc[0, 2] = -.1
    if fault == 'above_one': d.iloc[0, 2] = 1.1
    if fault == 'duplicate': d.iloc[1, 2:] = d.iloc[0, 2:]
    if fault == 'conflict': d.loc[1, 'mineral'] = 'other'
    if fault == 'descending': d = d[list(d.columns[:2])+list(d.columns[2:][::-1])]
    if fault == 'nonnumeric': d = d.rename(columns={'400': 'blue'})
    if fault == 'few_bands': d = d.iloc[:, :4]
    if fault == 'blank': d.loc[0, 'specimen_id'] = ' '
    d.to_csv(csv, index=False)
    with pytest.raises(ValueError): load_csv(csv)

def test_split_disjoint(csv):
    df, _, _ = load_csv(csv); parts = split_specimens(df)
    groups = [set(df.specimen_id.iloc[p]) for p in parts]
    assert all(not a & b for i, a in enumerate(groups) for b in groups[i+1:])
    assert sorted(np.concatenate(parts)) == list(range(len(df)))

def test_split_deterministic(csv):
    df, _, _ = load_csv(csv)
    assert all(np.array_equal(a,b) for a,b in zip(split_specimens(df), split_specimens(df)))

def test_split_classes(csv):
    df, _, _ = load_csv(csv)
    assert all(df.iloc[p].mineral.nunique() == 6 for p in split_specimens(df))

def test_insufficient_groups(csv):
    df, _, _ = load_csv(csv)
    with pytest.raises(ValueError): split_specimens(df.iloc[:3])

def test_nine_methods():
    assert len(models()) == 9

@pytest.mark.parametrize('name', ['SAM', 'Correlation', 'Euclidean'])
def test_matchers(name):
    X = np.array([[.1,.4,.9], [.9,.4,.1]])
    assert np.array_equal(models()[name].fit(X, np.array([0,1])).predict(X), [0,1])

def test_temperature_improves_nll():
    from scipy.special import softmax
    from sklearn.metrics import log_loss
    logits = np.array([[9.,0.,0.], [0.,9.,0.], [9.,0.,0.], [0.,0.,9.]])
    y = np.array([0,1,1,2]); t = temperature(logits,y)
    assert log_loss(y,softmax(logits/t,axis=1)) <= log_loss(y,softmax(logits,axis=1))

def test_conformal_rank():
    assert conformal_quantile(np.arange(9)/10, .2) == .7

def test_small_calibration_full_set():
    assert np.isinf(conformal_quantile([.2], .1))
