import numpy as np
from dmhd.solvers import nse2d
from dmhd.solvers.mhd2d import nonlinear, solve_mhd
from dmhd.timestep import if_step
from dmhd.solvers.nse2d import solve_nse
from dmhd.spectral import Grid, partial_x, partial_y, laplacian, poisson_inversion, jacobian
from helpers import lam
import pytest

def test_reduction():
    l = 2*np.pi
    N = 10
    g = Grid.make(l, N)
    omega = np.random.default_rng(0).standard_normal((N, N))
    psi = np.zeros(np.shape(omega))
    res1 = nse2d.nonlinear(omega, g)
    res2 = nonlinear(np.array([omega, psi]), g)
    assert np.max(np.abs(res1-res2[0]))  < 1e-12
    assert np.max(np.abs(res2[1])) == 0

@pytest.mark.parametrize("N", [20, 24, 28])
@pytest.mark.parametrize("l", [2*np.pi, 3])
def test_nonlinear(N, l):
    g = Grid.make(l,N)
    x, y = g.coords

    psi = np.cos(3*(2*np.pi/l)*x+ 2*np.pi/l*y)+ np.cos(2*(2*np.pi/l)*x+ 2*np.pi/l*y)
    omega = np.cos((2*np.pi/l)*x+ 2*np.pi/l*y)
    j_hat = nonlinear(np.array([omega, psi]), g)
    j_hat_hand_0 = np.fft.fft2(-1/2*(np.cos(2*(2*np.pi/l)*x) -np.cos(4*(2*np.pi/l)*x+2*(2*np.pi/l)*y))-1/4*(np.cos((2*np.pi/l)*x) -np.cos(3*(2*np.pi/l)*x+2*(2*np.pi/l)*y)))
    j_hat_hand_1 = np.fft.fft2(((2*np.pi/l)**4)*5/2*(np.cos((2*np.pi/l)*x) -np.cos(5*(2*np.pi/l)*x+2*(2*np.pi/l)*y)))
    j_hat_hand = np.array([j_hat_hand_1, j_hat_hand_0])
    max_j = np.max(np.abs(j_hat_hand))
    assert max_j > 0.1
    assert np.max(np.abs(j_hat-j_hat_hand)/max_j) < 1e-12

@pytest.mark.parametrize("N", [24, 30, 32])
@pytest.mark.parametrize("psi_seed", [0, 1, 2])
@pytest.mark.parametrize("omega_seed", [3, 4, 5])
def test_nl_conservation(N, psi_seed, omega_seed):
    L = 2*np.pi

    g = Grid.make(L,N)
    psi =  np.random.default_rng(psi_seed).standard_normal((N, N))
    psi_hat = np.fft.fft2(psi)*g.mask_twothirds
    psi = np.fft.ifft2(psi_hat)
    assert np.max(np.abs(psi.imag)) < 1e-13
    psi = psi.real
    rms_psi = np.sqrt(np.mean(psi**2))
    rms_grad_psi = np.sqrt(np.mean(((partial_x(psi,g).real)**2 + (partial_y(psi,g).real)**2)))

    j = -laplacian(psi, g).real
    rms_j = np.sqrt(np.mean(j**2))
    rms_grad_j = np.sqrt(np.mean(((partial_x(j,g).real)**2 + (partial_y(j,g).real)**2)))

    omega =  np.random.default_rng(omega_seed).standard_normal((N, N))
    omega_hat = np.fft.fft2(omega)*g.mask_twothirds
    omega = np.fft.ifft2(omega_hat)
    assert np.max(np.abs(omega.imag)) < 1e-13
    omega = omega.real
    rms_omega = np.sqrt(np.mean(omega**2))
    rms_grad_omega = np.sqrt(np.mean(((partial_x(omega,g).real)**2 + (partial_y(omega,g).real)**2)))

    phi = poisson_inversion(omega, g).real
    rms_phi = np.sqrt(np.mean(phi**2))
    rms_grad_phi = np.sqrt(np.mean(((partial_x(phi,g).real)**2 + (partial_y(phi,g).real)**2)))

    nl = np.fft.ifftn(nonlinear(np.array([omega, psi]), g), axes = (-2,-1))
    assert np.max(np.abs(nl.imag))/np.max(np.abs(nl.real))< 1e-14
    nl = nl.real
    rms_row0 = np.sqrt(np.mean(nl[0]**2))
    rms_row1 = np.sqrt(np.mean(nl[1]**2))
    
    assert np.abs((np.mean(phi*nl[0])+np.mean(j*nl[1]))/(np.abs(rms_phi*rms_row0)+np.abs(rms_j*rms_row1))) < 1e-14
    assert np.abs((np.mean(psi*nl[1]))/(rms_psi*rms_row1)) < 1e-14
    assert np.abs((np.mean(psi*nl[0])+np.mean(omega*nl[1]))/(np.abs(rms_psi*rms_row0)+np.abs(rms_omega*rms_row1))) < 1e-14

    assert rms_row0/(np.abs(rms_grad_omega*rms_grad_phi) + np.abs(rms_grad_j*rms_grad_psi)) > 0.03
    assert rms_row1/(rms_grad_psi*rms_grad_phi) > 0.1

@pytest.mark.parametrize("N", [20, 24, 28])
@pytest.mark.parametrize("n_steps", [1, 10**2, 2*10**2, 10**3])
@pytest.mark.parametrize("l", [2*np.pi, 3])
def test_linear(monkeypatch, N, n_steps, l):
    monkeypatch.setattr(
        "dmhd.solvers.mhd2d.nonlinear",
        lambda state, grid: np.zeros((2, N, N), dtype=complex),
    )
    g = Grid.make(l,N)
    x, y = g.coords
    omega0 = np.sin(2*(2*np.pi/l)*x)*np.cos(3*(2*np.pi/l)*y)
    psi0 = np.sin((2*np.pi/l)*x)*np.cos(3*(2*np.pi/l)*y)
    state = np.array([omega0, psi0])
    nu = 0.05
    eta = 0.03
    T = 1
    state_T = solve_mhd(state, nu, eta, T, n_steps, l)
    rateomega = 13 * nu * (2*np.pi/l)**2
    ratepsi = 10 * eta * (2*np.pi/l)**2
    decayomega = np.exp(-rateomega * T)
    decaypsi = np.exp(-ratepsi * T)
    assert decayomega > 0.01
    assert decaypsi > 0.01
    assert np.max(np.abs(state_T-np.array([omega0*decayomega, psi0*decaypsi]))) < 1e-12

@pytest.mark.parametrize("N", [20, 24, 28])
def test_psizero(monkeypatch, N):
    l = 2*np.pi
    g = Grid.make(l,N)
    omega0 = np.random.default_rng(0).standard_normal((N,N))
    psi0 = np.zeros(np.shape(omega0))
    state = np.array([omega0, psi0])
    la = lam(omega0, l)
    lamdt = 0.25
    nu = 0.05
    eta = 0.03
    T = 1
    n_steps = int(T/(lamdt/la)) + 1
    state_T = solve_mhd(state, nu, eta, T, n_steps, l)
    omega_T = solve_nse(omega0, nu, T, n_steps, l)

    monkeypatch.setattr(
            "dmhd.solvers.nse2d.nonlinear",
            lambda state, grid: np.zeros((N, N), dtype=complex),
    )
    omega_lin = solve_nse(omega0, nu, T, n_steps, l)

    assert np.max(np.abs((omega_lin-omega_T)/np.max(np.abs(omega_T)))) > 1e-1
    assert np.max(np.abs(state_T[0]-omega_T)/np.max(np.abs(omega_T))) < 1e-15
    assert np.max(np.abs(state_T[1])) == 0



def test_psieqphi():
    N = 24
    l = 2*np.pi
    g = Grid.make(l, N)
    nu = 0.05
    eta = nu

    omega0 = np.random.default_rng(0).standard_normal((N, N))
    omega0_hat = np.fft.fft2(omega0)*g.mask_twothirds
    omega0_hat[0][0] = 0
    omega0 = np.fft.ifft2(omega0_hat).real
    psi0 = poisson_inversion(omega0, g).real
    psi0_hat = np.fft.fft2(psi0)

    state0 = np.array([omega0, psi0])

    la = 2*lam(omega0, l)
    lamdt = 0.25
    T = 1
    n_steps = int(T/(lamdt/la)) + 1

    decay = np.exp(-nu*((g.kx_even_der**2 + g.ky_even_der**2))*T)

    assert np.max(np.abs(np.fft.ifft2(jacobian(psi0, omega0, g)))) > 0.5
    state_T = solve_mhd(state0, nu, eta, T, n_steps, l)
    state_hat_T = np.fft.fftn(state_T, axes=(-2,-1))
    assert np.max(np.abs(state_hat_T[0]-decay*omega0_hat)/np.max(np.abs(decay*omega0_hat))) < 1e-13
    assert np.max(np.abs(state_hat_T[1]-decay*psi0_hat)/np.max(np.abs(decay*psi0_hat))) < 1e-13


