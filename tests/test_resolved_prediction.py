import numpy as np
from gaiamock3plus.gaiamock_orbits import ALData, fit_fixed, SearchOptions
from gaiamock3plus.gaiamock_resolved import _predictive_score, fit_resolved_pair, ResolvedComponent


def test_predictive_gls():
    rng = np.random.default_rng(584)
    t, a, p, y = rng.normal(size=(4, 65))
    e = rng.uniform(.1, .4, 65)
    d = ALData(t, a, p, y, e)
    mask = t < .6
    fit = fit_fixed(d, mask=mask)
    q = _predictive_score(d, fit, 1, None)
    s, c = np.sin(a), np.cos(a)
    x = np.c_[s, t*s, c, t*c, p]/e[:,None]
    v = np.eye(sum(~mask))+x[~mask]@np.linalg.inv(x[mask].T@x[mask])@x[~mask].T
    z = ((y-fit.predicted_al_mas)/e)[~mask]
    assert np.isclose(q['rms']**2, z@np.linalg.solve(v,z)/len(z))
    assert np.isclose(q['log_scale'], np.linalg.slogdet(v)[1]/(2*len(z)))
    assert _predictive_score(d, fit_fixed(d), 1, None) is None


def test_paired_prediction():
    rng = np.random.default_rng(95)
    parts = []
    for j in range(2):
        t = np.linspace(-2.5,2.5,105)
        a, p, y = rng.normal(size=(3,len(t)))
        y = y*.05+2*p
        phase = 2*np.pi*t*365.25/235
        if j:
            y += np.sin(a)*(np.cos(phase)+.13*np.cos(2*phase))+.6*np.cos(a)*np.sin(phase)
        d = ALData(t,a,p,y,np.full(len(t),.05),dict(time_scale="TCB",reference_epoch_jd=2457936.875))
        parts.append(ResolvedComponent(100+j,np.arange(1,106),d))
    result = fit_resolved_pair(*parts,options=SearchOptions(backend="native",max_grid_size=1300))
    for split in ("interleaved","late"):
        r = result[split]
        assert r["host"] == 101
        assert r["prediction"]["rms"] <= r["test_rms"]
        assert r["prediction"]["nll"] < r["null_prediction"]["nll"]
        assert r["prediction"]["log_scale"] > 0
