from dmhd.spectral import Grid, partial_x, partial_y, laplacian, poisson_inversion, jacobian
from dmhd.solvers.nse2d import solve_nse
from dmhd.diagnostics import E, Z
from helpers import drift_helper, lam
import math
import scipy
import numpy as np
import pytest
import dataclasses 


@pytest.mark.parametrize("N", [24, 30, 32])
@pytest.mark.parametrize("psi_seed", [0, 1, 2])
@pytest.mark.parametrize("omega_seed", [3, 4, 5])
def test_jac_conservation(N, psi_seed, omega_seed):
    L = 2*np.pi

    g = Grid.make(L,N)
    psi =  np.random.default_rng(psi_seed).standard_normal((N, N))
    psi_hat = np.fft.fft2(psi)*g.mask_twothirds
    psi = np.fft.ifft2(psi_hat)
    assert np.max(np.abs(psi.imag)) < 1e-13
    psi = psi.real
    rms_psi = np.sqrt(np.mean(psi**2))
    rms_grad_psi = np.sqrt(np.mean(((partial_x(psi,g).real)**2 + (partial_y(psi,g).real)**2)))

    omega =  np.random.default_rng(omega_seed).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega = np.fft.ifft2(omega_hat)
    assert np.max(np.abs(omega.imag)) < 1e-13
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))
    rms_grad_omega = np.sqrt(np.mean(((partial_x(omega,g).real)**2 + (partial_y(omega,g).real)**2)))

    jac = np.fft.ifft2(jacobian(psi, omega, g)).real
    rms_jac = np.sqrt(np.mean(jac**2))

    assert np.abs(np.mean(jac*psi)/(rms_psi*rms_jac)) < 1e-14
    assert np.abs(np.mean(jac*omega)/(rms_omega*rms_jac)) < 1e-14
    assert np.abs(rms_jac/(rms_grad_omega*rms_grad_psi)) > 0.1


@pytest.mark.parametrize("N", [24, 30])
@pytest.mark.parametrize("psi_seed", [0, 1, 2])
@pytest.mark.parametrize("omega_seed", [3, 4, 5])
def test_jac_failure(N, psi_seed, omega_seed):
    L = 2*np.pi

    g = Grid.make(L,N)
    modes = np.fft.fftfreq(N, d=1/N)
    mx = np.meshgrid(modes, np.zeros(N), indexing="ij")[0]
    my = np.meshgrid(np.zeros(N), modes, indexing="ij")[1]
    M = N//3
    bad_mask = np.logical_and(np.abs(mx) <=M, np.abs(my) <= M )
    g = dataclasses.replace(g, mask_twothirds=bad_mask)

    psi =  np.random.default_rng(psi_seed).standard_normal((N, N))
    psi_hat = np.fft.fft2(psi)*g.mask_twothirds
    psi = np.fft.ifft2(psi_hat)
    psi = psi.real
    rms_psi = np.sqrt(np.mean(psi**2))

    omega =  np.random.default_rng(omega_seed).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega = np.fft.ifft2(omega_hat)
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))

    jac = np.fft.ifft2(jacobian(psi, omega, g)).real
    rms_jac = np.sqrt(np.mean(jac**2))

    assert np.abs(np.mean(jac*psi)/(rms_psi*rms_jac)) > 1e-4
    assert np.abs(np.mean(jac*omega)/(rms_omega*rms_jac)) > 1e-4

def test_drift():
    N = 24
    l = 2*np.pi
    nu = 0
    T = 1
    g = Grid.make(l,N)
    floor_relative = 2e-16
    omega =  np.random.default_rng(0).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega_hat[0,0] = 0
    omega = np.fft.ifft2(omega_hat)
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))
    omega = omega/rms_omega
    Es, Zs, dEs, dZs, n_steps = drift_helper(omega, l, T)

    assert not( max(Es) <= 20*floor_relative)
    assert not( max(Zs) <= 20*floor_relative)
    counter = 0
    for i in range(1, len(n_steps)):
        if not (Zs[i] <= 20*floor_relative) and not(Zs[i-1] <= 20*floor_relative):
            counter += 1
            assert np.abs((Zs[i-1]/Zs[i]-24)/24) < 0.4
        assert np.abs(dEs[i]) <= np.abs(dEs[0])*16**(-i) + floor_relative
    assert counter >= 3


def test_budget():
    N = 24
    l = 2*np.pi
    nu = 1e-3
    T = 1
    g = Grid.make(l,N)
    n = 64
    dt = T/n
    J = 16
    delt = T/J
    m = n//J
    omega =  np.random.default_rng(0).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega_hat[0,0] = 0
    omega = np.fft.ifft2(omega_hat)
    omega = omega.real
    omega_j = omega
    la = lam(omega, l, T)
    assert la*dt < 0.3
    Es, Zs = [E(omega_j, g)], [Z(omega_j)]
    for i in range(J):
        omega_j = solve_nse(omega_j, nu, delt, m, l)
        Es.append(E(omega_j, g))
        Zs.append(Z(omega_j))
    integ = 2*nu*scipy.integrate.simpson(Zs, dx = delt)
    dE = Es[-1] - Es[0]
    R = dE + integ
    assert dE < 0
    assert np.abs(R/np.abs(dE)) < 1e-9
    assert np.abs(dE)/Es[0] < 0.05
    assert np.abs(dE)/Es[0] > 0.01


