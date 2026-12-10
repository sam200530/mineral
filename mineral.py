"""Reproducible mineral classification and uncertainty experiment."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42

def load_csv(path):
    """Wide CSV: specimen_id, mineral, then strictly ascending numeric nm columns."""
    df = pd.read_csv(path)
    if not {'specimen_id', 'mineral'} <= set(df):
        raise ValueError('Required columns: specimen_id, mineral')
    if df.empty or df.isna().any().any():
        raise ValueError('Empty data or missing values')
    if (df[['specimen_id', 'mineral']].astype(str).apply(lambda s: s.str.strip()) == '').any().any():
        raise ValueError('Blank metadata')
    cols = [c for c in df if c not in ('specimen_id', 'mineral')]
    try:
        wavelengths = np.asarray(cols, float)
        X = df[cols].to_numpy(float)
    except ValueError as exc:
        raise ValueError('Spectral columns must be numeric wavelengths and reflectances') from exc
    if len(cols) < 3 or not np.isfinite(wavelengths).all() or np.any(np.diff(wavelengths) <= 0) or np.any(wavelengths <= 0):
        raise ValueError('Need at least three positive, ascending, unique wavelengths in nm')
    if not np.isfinite(X).all() or (X < 0).any() or (X > 1).any():
        raise ValueError('Reflectance must be finite and in [0, 1]')
    if df.groupby('specimen_id').mineral.nunique().max() > 1:
        raise ValueError('A specimen has conflicting mineral labels')
    if pd.DataFrame(X).duplicated().any():
        raise ValueError('Duplicate spectrum detected (including across specimens)')
    return df, wavelengths, X

def split_specimens(df, seed=SEED):
    """Class-stratified four-way group split; all scans of a specimen stay together."""
    rng = np.random.default_rng(seed)
    ids = [[], [], [], []]
    for _, group in df.groupby('mineral', sort=True):
        specimens = group.specimen_id.unique().copy()
        if len(specimens) < 8:
            raise ValueError('Each mineral needs at least eight independent specimens')
        rng.shuffle(specimens)
        n = len(specimens)
        a, b, c = max(1, int(n*.5)), max(1, int(n*.2)), max(1, int(n*.15))
        for dest, part in zip(ids, np.split(specimens, [a, a+b, a+b+c])):
            dest.extend(part)
    return tuple(np.flatnonzero(df.specimen_id.isin(s)) for s in ids)

def simulate(path, seed=SEED):
    """Illustrative absorption shapes, NOT measured mineral reference spectra."""
    rng = np.random.default_rng(seed)
    w = np.arange(400, 2501, 10)
    bands = {'kaolinite': [1400, 2160, 2200], 'calcite': [1870, 2335],
             'muscovite': [1410, 2205, 2350], 'hematite': [530, 880],
             'chlorite': [1400, 2250, 2355], 'gypsum': [1450, 1750, 1940, 2210]}
    rows = []
    for name, centers in bands.items():
        for specimen in range(32):
            shift = rng.normal(0, 5)
            base = .55 + rng.normal(0, .045) + rng.normal(0, .025)*(w-1400)/1000
            for center in centers:
                base -= rng.uniform(.07, .22)*np.exp(-.5*((w-center-shift)/rng.uniform(18, 45))**2)
            for scan in range(3):
                x = np.clip(base*rng.uniform(.92, 1.08)+rng.normal(0, .006, len(w)), 0, 1)
                rows.append([f'{name}_{specimen:03}', name, *x])
    pd.DataFrame(rows, columns=['specimen_id', 'mineral', *map(str, w)]).to_csv(path, index=False)

class Matcher:
    def __init__(self, metric):
        self.metric = metric
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.references = np.array([X[y == c].mean(0) for c in self.classes_])
        return self
    def predict(self, X):
        r = self.references
        if self.metric == 'euclidean':
            d = ((X[:, None]-r)**2).mean(2)
        else:
            if self.metric == 'correlation':
                X, r = X-X.mean(1, keepdims=True), r-r.mean(1, keepdims=True)
            d = 1-X@r.T/np.maximum(np.linalg.norm(X, axis=1)[:, None]*np.linalg.norm(r, axis=1), 1e-12)
        return self.classes_[d.argmin(1)]

def models():
    return {'SAM': Matcher('angle'), 'Correlation': Matcher('correlation'),
            'Euclidean': Matcher('euclidean'),
            'SVM': make_pipeline(StandardScaler(), SVC(C=5)),
            'RandomForest': RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=-1),
            'ExtraTrees': ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=-1),
            'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
            'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)),
            'LDA': make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))}

def temperature(logits, y):
    result = minimize_scalar(lambda t: log_loss(y, softmax(logits/t, axis=1), labels=np.arange(logits.shape[1])), bounds=(.05, 20), method='bounded')
    return float(result.x)

def conformal_quantile(scores, alpha):
    if not 0 < alpha < 1 or len(scores) == 0:
        raise ValueError('Require scores and 0 < alpha < 1')
    k = int(np.ceil((len(scores)+1)*(1-alpha)))
    return float(np.sort(scores)[k-1]) if k <= len(scores) else float('inf')

def ece(p, y):
    confidence, correct = p.max(1), p.argmax(1) == y
    bins = np.minimum((confidence*10).astype(int), 9)
    return sum(np.mean(m)*abs(correct[m].mean()-confidence[m].mean()) for b in range(10) if (m := bins == b).any())

def logits_for(model, X):
    z = model.decision_function(X)
    return np.column_stack([np.zeros(len(z)), z]) if z.ndim == 1 else z

def run(csv, out, alpha=.1):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df, w, X = load_csv(csv)
    train, probcal, confcal, test = split_specimens(df)
    classes, y = np.unique(df.mineral, return_inverse=True)
    if len(classes) < 2:
        raise ValueError('Classification requires at least two mineral classes')
    manifest = df[['specimen_id', 'mineral']].copy()
    for name, ix in zip(['train', 'probability_calibration', 'conformal_calibration', 'test'], [train, probcal, confcal, test]):
        manifest.loc[ix, 'split'] = name
    manifest.to_csv(out/'split_manifest.csv', index=False)
    rng = np.random.default_rng(SEED)
    conditions = {'clean': X[test], 'noise_0.02': np.clip(X[test]+rng.normal(0, .02, X[test].shape), 0, 1),
                  'blur_30nm': gaussian_filter1d(X[test], 30/np.median(np.diff(w)), axis=1),
                  'illumination_0.7': X[test]*.7}
    rows = []
    for name, model in models().items():
        model.fit(X[train], y[train])
        for condition, data in conditions.items():
            pred = model.predict(data)
            rows.append(dict(method=name, condition=condition, accuracy=accuracy_score(y[test], pred), macro_f1=f1_score(y[test], pred, average='macro')))
    results = pd.DataFrame(rows); results.to_csv(out/'benchmark.csv', index=False)
    # Fixed model chosen in advance; test scores never select model/calibration settings.
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)).fit(X[train], y[train])
    T = temperature(logits_for(model, X[probcal]), y[probcal])
    pcal = softmax(logits_for(model, X[confcal])/T, axis=1)
    scores = 1-pcal[np.arange(len(confcal)), y[confcal]]
    # One max score per specimen: conservative simultaneous coverage of its scans.
    grouped = pd.DataFrame({'id': df.specimen_id.iloc[confcal].values, 'score': scores}).groupby('id').score.max().to_numpy()
    q = conformal_quantile(grouped, alpha)
    uncertainty = []
    for condition, data in conditions.items():
        logits = logits_for(model, data)
        raw, p = softmax(logits, axis=1), softmax(logits/T, axis=1)
        sets = (1-p) <= q
        covered = sets[np.arange(len(test)), y[test]]
        specimen_coverage = pd.DataFrame({'id': df.specimen_id.iloc[test].values, 'covered': covered}).groupby('id').covered.all().mean()
        uncertainty.append(dict(condition=condition, nll_raw=log_loss(y[test], raw), nll_calibrated=log_loss(y[test], p), ece_raw=ece(raw, y[test]), ece_calibrated=ece(p, y[test]), scan_coverage=float(covered.mean()), specimen_coverage=float(specimen_coverage), mean_set_size=float(sets.sum(1).mean())))
        pd.DataFrame({'specimen_id': df.specimen_id.iloc[test].values, 'truth': classes[y[test]], 'prediction': classes[p.argmax(1)], 'confidence': p.max(1), 'prediction_set': ['|'.join(classes[s]) for s in sets]}).to_csv(out/f'predictions_{condition}.csv', index=False)
    pd.DataFrame(uncertainty).to_csv(out/'uncertainty.csv', index=False)
    (out/'metadata.json').write_text(json.dumps({'seed': SEED, 'temperature': T, 'alpha': alpha, 'conformal_threshold': q if np.isfinite(q) else 'infinity', 'specimens_conformal': len(grouped), 'classes': classes.tolist(), 'rows': len(df)}, indent=2))
    fig, ax = plt.subplots(figsize=(10, 5))
    results.pivot(index='method', columns='condition', values='macro_f1').plot.bar(ax=ax)
    ax.set(ylabel='Macro F1', ylim=(0, 1.05), title='Held-out specimens: acquisition stress tests'); fig.tight_layout(); fig.savefig(out/'benchmark.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ix, (probs, label) in enumerate([(raw, 'Raw'), (p, 'Temperature calibrated')]):
        confidence = probs.max(1); correct = probs.argmax(1) == y[test]
        points = [(confidence[m].mean(), correct[m].mean()) for lo in np.arange(0, 1, .1) if (m := (confidence > lo) & (confidence <= lo+.1)).any()]
        if points: axes[0].plot(*np.array(points).T, 'o-', label=label)
    axes[0].plot([0, 1], [0, 1], '--', color='gray'); axes[0].legend(); axes[0].set(xlabel='Confidence', ylabel='Accuracy', title='Illumination shift reliability')
    axes[1].bar([r['condition'] for r in uncertainty], [r['mean_set_size'] for r in uncertainty]); axes[1].tick_params(axis='x', rotation=30); axes[1].set(ylabel='Mean prediction set size', title='Conformal uncertainty'); fig.tight_layout(); fig.savefig(out/'uncertainty.png', dpi=160); plt.close(fig)
    print(results.to_string(index=False)); print(pd.DataFrame(uncertainty).to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--alpha', type=float, default=.1)
    args = parser.parse_args()
    if not 0 < args.alpha < 1: parser.error('alpha must be between zero and one')
    if args.csv is None:
        args.out.mkdir(parents=True, exist_ok=True)
        args.csv = args.out/'synthetic_spectra.csv'; simulate(args.csv)
    run(args.csv, args.out, args.alpha)
