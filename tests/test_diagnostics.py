import numpy as np
import pytest
from dmhd.diagnostics import E, Z, parseval
from dmhd.spectral import Grid

@pytest.mark.parametrize("l", [np.pi*2, 3])
def test_metrics(l):
    N = 24
    g = Grid.make(l, N)
    x, y = g.coords
    omega = np.cos(2*np.pi*(3*x + y)/l) + np.cos(2*np.pi*(2*x+y)/l)
    Eref = 0.075/(2*np.pi/l)**2
    Zref = 0.5
    assert np.abs(Eref -E(omega, g)) < 1e-14
    assert np.abs(Zref - Z(omega)) < 1e-14


def test_pos_par():
    N = 24
    l = 2*np.pi
    g = Grid.make(l,N)
    omega =  np.random.default_rng(0).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega_hat[0,0] = 0
    omega = np.fft.ifft2(omega_hat).real
    assert E(omega, g) > 0
    assert np.abs((parseval(omega, g)[0]-parseval(omega, g)[1])/parseval(omega, g)[0]) < 1e-14