import numpy as np
from src import stage1_models as M


def toy(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=n)) > 1.0).astype(np.float32)
    return X, y


def test_all_three_uncertainty_options_learn_and_return_valid_outputs():
    Xtr, ytr = toy(6000, 0); Xva, yva = toy(2000, 1); Xte, yte = toy(2000, 2)
    for kind, mk in (("cutoff", ["cutoff"]), ("evidential", ["evidential"]), ("ensemble", ["ens"] * 3)):
        models = [M.train_one("evidential" if kind == "evidential" else "cutoff", Xtr, ytr, Xva, yva, seed=i, epochs=20, bs=256)
                  for i in range(len(mk))]
        p, u = M.predict(kind, models, Xte)
        assert p.shape == u.shape == (2000,) and ((p >= 0) & (p <= 1)).all() and np.isfinite(u).all()
        assert M.auroc(p, yte) > 0.9
        assert M.ece(p, yte) < 0.15


def test_uncertainty_higher_on_boundary_cases():
    Xtr, ytr = toy(8000, 0); Xva, yva = toy(2000, 1); Xte, yte = toy(4000, 2)
    ms = [M.train_one("evidential", Xtr, ytr, Xva, yva, seed=0, epochs=20, bs=256)]
    p, u = M.predict("evidential", ms, Xte)
    err = ((p > 0.5) != (yte > 0.5)).astype(float)
    assert M.auroc(u, err) > 0.6                                  # uncertain windows are more often wrong


def test_param_count_is_tiny():
    m = M.TinyMLP(40, 1)
    assert m.n_params() < 2500


def test_ece_and_auroc_basics():
    y = np.array([0, 0, 1, 1.0]); assert M.auroc(np.array([.1, .2, .8, .9]), y) == 1.0
    assert M.ece(np.array([0.0, 0.0, 1.0, 1.0]), y) == 0.0
