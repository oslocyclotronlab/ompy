import numpy as np
import ompy as om


def test_decompose_nld_size_float_grid():
    """E_nld must have Ex.size + Eg.size - 1 bins also when the bin centres
    carry floating-point noise (120 keV grid, Ex 6.06-9.90, Eg 2.10-9.90)."""
    edges = np.round(np.arange(0.0, 10.0 + 0.06, 0.12), 6)
    mids = 0.5 * (edges[1:] + edges[:-1])
    Ex, Eg = mids[mids >= 6.0], mids[mids >= 2.0]
    Emin, Emax = Ex.min() - Eg.max(), Ex.max() - Eg.min()
    assert np.ceil((Emax - Emin) / (Ex[1] - Ex[0])) != np.round((Emax - Emin) / (Ex[1] - Ex[0]))
    rng = np.random.default_rng(1)
    values = np.where(Eg[None, :] <= Ex[:, None], 100.0, 0.0) * rng.uniform(0.5, 1.5, (Ex.size, Eg.size))
    mat = om.Matrix(values=values, Ex=Ex, Eg=Eg)
    std = om.Matrix(values=np.sqrt(values), Ex=Ex, Eg=Eg)
    ext = om.Extractor()
    ext.options = {"maxiter": 5}
    nld, gsf = ext.decompose(mat, std=std)
    assert nld.values.size == Ex.size + Eg.size - 1
    assert gsf.values.size == Eg.size
