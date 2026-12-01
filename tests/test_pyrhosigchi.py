import os
import numpy as np
import pytest
from numpy.testing import assert_allclose
import ompy as om

DATAPATH = os.path.abspath(__file__)

Egmin = 1345.0
Exmin = 2545.0
Exmax = 6845.0
nit = 51


def get_path(path):
    return os.path.abspath(os.path.join(DATAPATH, path))


def load_firstgen():
    fg = om.Matrix(path=get_path("../test_data/Ni63_firstgen.m"))
    fgerr = om.Matrix(path=get_path("../test_data/Ni63_firstgenerr.m"))
    fg.rebin(axis='Ex', mids=fg.Eg)
    fgerr.rebin(axis='Ex', mids=fgerr.Eg)
    return fg, fgerr


def test_pyrhosigchi():
    """ Compare with the output of the Fortran rhosigchi """
    fg, fgerr = load_firstgen()
    nld, gsf = om.pyrhosigchi.pyrhosigchi(fg, fgerr, Exmin,
                                          Exmax, Egmin, nit=nit)

    nld_correct = \
        om.Matrix(path=get_path("../test_data/Ni63_rho.m"))
    gsf_correct = \
        om.Matrix(path=get_path("../test_data/Ni63_sig.m"))

    nld_correct = om.Vector(E=nld_correct.Eg, values=nld_correct.values[0, :],
                            std=nld_correct.values[1, :], units="keV")
    gsf_correct = om.Vector(E=gsf_correct.Eg, values=gsf_correct.values[0, :],
                            std=gsf_correct.values[1, :], units="keV")

    nld_correct.cut(Emin=nld.E[0], Emax=nld.E[-1], inplace=True)
    gsf_correct.cut(Emax=gsf.E[-1], inplace=True)

    # Relative tolerance: the reference is single precision Fortran output.
    # (An absolute decimal=4 check is meaningless for values ~0.1.)
    assert_allclose(nld.values, nld_correct.values, rtol=1e-5)
    assert_allclose(gsf.values, gsf_correct.values, rtol=1e-5)


def test_pyrhosigchi_invariant_to_row_scaling():
    """ The method only sees row-normalized spectra, so multiplying each
    Ex row of the first generation matrix *and its uncertainty* by an
    arbitrary factor must not change the result.

    The reference data above are already normalized to 1 per row, so this
    is what checks that the uncertainties are normalized together with the
    spectra (as sFgN = sFg/sum(Fg) in the Fortran rhosigchi).
    """
    fg, fgerr = load_firstgen()
    nld, gsf = om.pyrhosigchi.pyrhosigchi(fg.copy(), fgerr.copy(), Exmin,
                                          Exmax, Egmin, nit=nit, nunc=2,
                                          rng=np.random.default_rng(1))

    scale = np.random.default_rng(2).uniform(10, 1e4, size=fg.shape[0])
    fg_s, fgerr_s = fg.copy(), fgerr.copy()
    fg_s.values = fg_s.values * scale[:, np.newaxis]
    fgerr_s.values = fgerr_s.values * scale[:, np.newaxis]
    nld_s, gsf_s = om.pyrhosigchi.pyrhosigchi(fg_s, fgerr_s, Exmin,
                                              Exmax, Egmin, nit=nit, nunc=2,
                                              rng=np.random.default_rng(1))

    assert_allclose(nld_s.values, nld.values, rtol=1e-6)
    assert_allclose(gsf_s.values, gsf.values, rtol=1e-6)


def test_normalize():
    """ Rows are normalized to 1 within the limits, uncertainties are
    scaled by the same factor and zero rows stay zero. """
    mat = np.array([[0., 0., 0., 0.],
                    [1., 2., 3., 4.],
                    [2., 2., 4., 0.],
                    [0., 0., 0., 0.]])
    std = np.sqrt(mat) + 0.5
    igmax = np.array([0, 4, 3, 4])
    res, err = om.pyrhosigchi.normalize(mat, std, 1, 4, 1, igmax)

    assert_allclose(res[1, 1:4], np.array([2., 3., 4.])/9)
    assert_allclose(err[1, 1:4], std[1, 1:4]/9)
    assert_allclose(res[2, 1:3], np.array([2., 4.])/6)
    assert_allclose(err[2, 1:3], std[2, 1:3]/6)
    # outside the limits, and the all-zero row, stay zero
    assert np.all(res[0] == 0) and np.all(err[0] == 0)
    assert np.all(res[3] == 0) and np.all(err[3] == 0)
    assert res[1, 0] == 0 and res[2, 3] == 0


if __name__ == "__main__":
    test_pyrhosigchi()
    test_pyrhosigchi_invariant_to_row_scaling()
    test_normalize()
