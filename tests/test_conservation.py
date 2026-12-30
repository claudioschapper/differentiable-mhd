from dmhd.spectral import Grid, partial_x, partial_y, laplacian, poisson_inversion, jacobian
from dmhd.solvers.nse2d import solve_nse
from dmhd.solvers.mhd2d import solve_mhd
from dmhd.diagnostics import E, Z, Ch, mspot
from helpers import drift_helper, lam, drift_helper_mhd, lamex
import math
import scipy
import numpy as np
import pytest
import dataclasses 


@pytest.mark.parametrize("N", [24, 30, 32])
@pytest.mark.parametrize("phi_seed", [0, 1, 2])
@pytest.mark.parametrize("omega_seed", [3, 4, 5])
def test_jac_conservation(N, phi_seed, omega_seed):
    L = 2*np.pi

    g = Grid.make(L,N)
    phi =  np.random.default_rng(phi_seed).standard_normal((N, N))
    phi_hat = np.fft.fft2(phi)*g.mask_twothirds
    phi = np.fft.ifft2(phi_hat)
    assert np.max(np.abs(phi.imag)) < 1e-13
    phi = phi.real
    rms_phi = np.sqrt(np.mean(phi**2))
    rms_grad_phi = np.sqrt(np.mean(((partial_x(phi,g).real)**2 + (partial_y(phi,g).real)**2)))

    omega =  np.random.default_rng(omega_seed).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega = np.fft.ifft2(omega_hat)
    assert np.max(np.abs(omega.imag)) < 1e-13
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))
    rms_grad_omega = np.sqrt(np.mean(((partial_x(omega,g).real)**2 + (partial_y(omega,g).real)**2)))

    jac = np.fft.ifft2(jacobian(phi, omega, g)).real
    rms_jac = np.sqrt(np.mean(jac**2))

    assert np.abs(np.mean(jac*phi)/(rms_phi*rms_jac)) < 1e-14
    assert np.abs(np.mean(jac*omega)/(rms_omega*rms_jac)) < 1e-14
    assert np.abs(rms_jac/(rms_grad_omega*rms_grad_phi)) > 0.1


@pytest.mark.parametrize("N", [24, 30])
@pytest.mark.parametrize("phi_seed", [0, 1, 2])
@pytest.mark.parametrize("omega_seed", [3, 4, 5])
def test_jac_failure(N, phi_seed, omega_seed):
    L = 2*np.pi

    g = Grid.make(L,N)
    modes = np.fft.fftfreq(N, d=1/N)
    mx = np.meshgrid(modes, np.zeros(N), indexing="ij")[0]
    my = np.meshgrid(np.zeros(N), modes, indexing="ij")[1]
    M = N//3
    bad_mask = np.logical_and(np.abs(mx) <=M, np.abs(my) <= M )
    g = dataclasses.replace(g, mask_twothirds=bad_mask)

    phi =  np.random.default_rng(phi_seed).standard_normal((N, N))
    phi_hat = np.fft.fft2(phi)*g.mask_twothirds
    phi = np.fft.ifft2(phi_hat)
    phi = phi.real
    rms_phi = np.sqrt(np.mean(phi**2))

    omega =  np.random.default_rng(omega_seed).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega = np.fft.ifft2(omega_hat)
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))

    jac = np.fft.ifft2(jacobian(phi, omega, g)).real
    rms_jac = np.sqrt(np.mean(jac**2))

    assert np.abs(np.mean(jac*phi)/(rms_phi*rms_jac)) > 1e-4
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
    la = lam(omega, l)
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


def test_driftmhd():
    N = 24
    l = 2*np.pi
    nu = eta = 0
    T = 1
    g = Grid.make(l,N)
    floor_relative = 1e-14

    omega =  np.random.default_rng(0).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega_hat[0,0] = 0
    omega = np.fft.ifft2(omega_hat)
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))
    omega = omega/rms_omega

    psi =  np.random.default_rng(1).standard_normal((N, N))
    psi_hat = np.fft.fft2(psi)*g.mask_twothirds
    psi_hat[0,0] = 0
    psi = np.fft.ifft2(psi_hat)
    j = -laplacian(psi, g)
    j = j.real
    rms_j = np.sqrt(np.mean(j**2))
    j = j/rms_j
    psi = poisson_inversion(j, g)
    psi = psi.real
    
    state = np.array([omega, psi])

    Es, Chs, msps, dEs, dChs, dmsps, n_steps = drift_helper_mhd(state, l, T)
    guard_floor = 1e-16
    assert not( max(Es) <= 20*guard_floor)
    assert not( max(Chs) <= 20*guard_floor)
    assert not( max(msps) <= 20*guard_floor)
    counter = 0

    for i in range(1, len(n_steps)):
        if not (Chs[i] <= 20*guard_floor) and not(Chs[i-1] <= 20*guard_floor):
            counter += 1
            assert np.abs((Chs[i-1]/Chs[i]-16)/16) < 0.3
        assert np.abs(dEs[i]) <= np.abs(dEs[0])*16**(-i) + floor_relative    
        assert np.abs(dmsps[i]) <= np.abs(dmsps[0])*16**(-i) + floor_relative    
    assert counter >= 3

def test_budget_mhd():
    N = 24
    l = 2*np.pi
    nu = 1e-3
    eta = 3e-3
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
    rms_omega = np.sqrt(np.mean(omega**2))
    omega = omega/rms_omega

    psi =  np.random.default_rng(1).standard_normal((N, N))
    psi_hat = np.fft.fft2(psi)*g.mask_twothirds
    psi_hat[0,0] = 0
    psi = np.fft.ifft2(psi_hat)
    j = -laplacian(psi, g)
    j = j.real
    rms_j = np.sqrt(np.mean(j**2))
    j = 2*j/rms_j
    psi = poisson_inversion(j, g)
    psi = psi.real

    state = np.array([omega, psi])

    la = lamex(state, l)
    assert la*dt < 0.3
    Es, Chs, msps = [E(state[0], g)+ E(j, g)], [Ch(state, g)], [mspot(state)]
    msos, msjs, msbs, omegajs, = [np.mean(omega**2)], [np.mean(j**2)], [np.mean(psi*j)], [np.mean(omega*j)]

    for i in range(J):
        state = solve_mhd(state, nu, eta, delt, m, l)
        j = -laplacian(state[1], g)
        Es.append(E(state[0], g)+ E(j, g))
        Chs.append(Ch(state,g))
        msps.append(mspot(state))
        msos.append(np.mean(state[0]**2))
        msjs.append(np.mean(j**2))
        msbs.append(np.mean(state[1]*j))
        omegajs.append(np.mean(state[0]*j))

    integE = nu*scipy.integrate.simpson(msos, dx = delt) + eta*scipy.integrate.simpson(msjs, dx = delt)
    dE = Es[-1] - Es[0]
    RE = dE + integE
    integCh = (nu+eta)*scipy.integrate.simpson(omegajs, dx = delt)
    dCh = Chs[-1] - Chs[0]
    RCh = dCh + integCh
    integmsp = eta*scipy.integrate.simpson(msbs, dx = delt)
    dmsp = msps[-1] - msps[0]
    Rmsp = dmsp + integmsp

    assert np.abs(RE/dE) < 1e-8
    assert np.abs(dE/Es[0]) < 0.2
    assert np.abs(dE/Es[0]) > 0.01
    assert np.abs(RCh/dCh) < 3e-6
    assert np.abs(dCh/Chs[0]) < 0.2
    assert np.abs(dCh/Chs[0]) > 0.01
    assert np.abs(Rmsp/dmsp) < 1e-7
    assert np.abs(dmsp/msps[0]) < 0.3
    assert np.abs(dmsp/msps[0]) > 0.01
