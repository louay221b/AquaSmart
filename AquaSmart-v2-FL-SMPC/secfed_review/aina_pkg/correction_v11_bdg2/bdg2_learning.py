"""On-site BDG2 training from a private V6-equivalent site bundle."""
import sys
from pathlib import Path
import numpy as np
from bdg2_settings import BASE, DIM, sha

sys.path.insert(0, str(BASE / 'sims'))
import rcore as r


def load_bundle(path, plan, run, site):
    path = Path(path)
    if sha(path) != run['bundle_sha256'][site]:
        raise ValueError(f'Private bundle SHA256 mismatch for {site}')
    with np.load(path, allow_pickle=False) as d:
        if set(d.files) != {'train', 'test_moments'}:
            raise ValueError('Unexpected keys in private site bundle')
        train = np.array(d['train'], dtype=np.float64)
        moments = np.array(d['test_moments'], dtype=np.float64)
    if train.shape != (plan['sites'][site]['train'], DIM + 1):
        raise ValueError('Training sample count or dimension mismatch')
    if moments.shape != (DIM + 2, DIM + 2) or round(float(moments[DIM,DIM])) != plan['sites'][site]['test']:
        raise ValueError('Test sufficient statistics mismatch')
    if not np.isfinite(train).all() or not np.isfinite(moments).all():
        raise ValueError('Non-finite BDG2 data')
    return train, moments


def feature_moments(train, total_train):
    x = train[:, :DIM]
    return np.r_[x.sum(axis=0), (x*x).sum(axis=0)] / total_train


def normalizer(aggregate):
    mu = aggregate[:DIM]
    second = aggregate[DIM:]
    sd = np.sqrt(np.maximum(0., second - mu * mu))
    return mu, np.where(sd < 1e-8, 1., sd)


def normalize_train(train, scaler):
    mu, sd = scaler
    return (train[:, :DIM] - mu)/sd, train[:, DIM]


def local_step(train_xy, name, sizes, model, config, rng):
    """Reproduce V6 sequential FedAvg RNG scheduling at every separate client."""
    update = None
    for peer, count in sizes.items():
        if peer == name:
            update = r.local_train(*train_xy, model, config['alpha'], rng,
                                   epochs=config['epochs'], lr=config['lr'])
        else:
            for _ in range(config['epochs']):
                rng.permutation(count)
    return update * (sizes[name]/sum(sizes.values()))


def personalize(train_xy, name, names, model, run):
    cfg = run['sgd_config']
    rng = np.random.default_rng(np.random.SeedSequence([run['seed'], names.index(name), 913]))
    return r.local_train(*train_xy, model, cfg['alpha'], rng,
                         epochs=cfg['epochs'], lr=cfg['lr'])


def site_sse(moments, normalized_model, scaler):
    mu, sd = scaler
    slopes = normalized_model[:-1] / sd
    v = np.r_[slopes, normalized_model[-1] - mu @ slopes, -1.]
    sse = float(v @ moments @ v)
    tol = 1e-9 * max(1., float(np.abs(v) @ np.abs(moments) @ np.abs(v)))
    if sse < -tol:
        raise ValueError(f'Unstable negative BDG2 SSE {sse}')
    return max(0., sse)


def test_contribution(moments, model, personal, scaler, sites_count, test_total):
    n = moments[DIM,DIM]
    e_global = site_sse(moments, model, scaler)
    e_personal = site_sse(moments, personal, scaler)
    return np.array([
        e_global/test_total, e_personal/test_total,
        np.sqrt(e_global/n)/sites_count, np.sqrt(e_personal/n)/sites_count,
        moments[DIM,-1]/test_total, moments[-1,-1]/test_total,
    ],dtype=float)


def decode_metrics(values):
    global_mse, personal_mse, global_macro, personal_macro, label_mean, label_sq = values
    variance = label_sq - label_mean ** 2
    if min(global_mse, personal_mse, global_macro, personal_macro) < 0 or variance <= 0:
        raise ValueError('Invalid test statistics')
    return {
        'global': {'micro': float(np.sqrt(global_mse)), 'macro': float(global_macro),
                   'r2': float(1 - global_mse / variance)},
        'personalized': {'micro': float(np.sqrt(personal_mse)), 'macro': float(personal_macro),
                         'r2': float(1 - personal_mse / variance)},
    }
