import numpy as np
from dmhd.solvers.nse2d import solve_nse, nonlinear
from dmhd.timestep import if_step
from dmhd.spectral import Grid, partial_x, partial_y, laplacian, poisson_inversion, jacobian
import pytest


@pytest.mark.parametrize("N", [20, 24, 28])
@pytest.mark.parametrize("n_steps", [1, 10**2, 2*10**2, 10**3])
@pytest.mark.parametrize("l", [2*np.pi, 3])
def test_linear(monkeypatch, N, n_steps, l):
    monkeypatch.setattr(
        "dmhd.solvers.nse2d.nonlinear",
        lambda omega, l, grid: np.zeros((N, N), dtype=complex),
    )
    g = Grid.make(l,N)
    x, y = g.coords
    omega0 = np.sin(2*(2*np.pi/l)*x)*np.cos(3*(2*np.pi/l)*y)
    nu = 0.05
    T = 1
    omega_T = solve_nse(omega0, nu, T, n_steps, l)
    rate = 13 * nu * (2*np.pi/l)**2
    decay = np.exp(-rate * T)
    assert decay > 0.01
    assert np.max(np.abs(omega_T-omega0*decay)) < 1e-12

@pytest.mark.parametrize("N", [20, 24, 28])
@pytest.mark.parametrize("l", [2*np.pi, 3])
def test_nonlinear(N, l):
    g = Grid.make(l,N)
    x, y = g.coords

    omega = np.cos(3*(2*np.pi/l)*x+ 2*np.pi/l*y)+ np.cos(2*(2*np.pi/l)*x+ 2*np.pi/l*y)
    j_hat = nonlinear(omega, l, g)
    j_hat_hand = np.fft.fft2(-1/20*(np.cos((2*np.pi/l)*x) -np.cos(5*(2*np.pi/l)*x+2*(2*np.pi/l)*y)))
    max_j = np.max(np.abs(j_hat_hand))
    assert max_j > 0.1
    assert np.max(np.abs(j_hat-j_hat_hand)/max_j) < 1e-12
    
    predicted = np.zeros(j_hat.shape, dtype=bool)
    for i in [-1, 1]:
        predicted[i*5, i*2] = True
        predicted[i*1, 0] = True
    
    assert np.min(np.abs(j_hat[predicted])) > N**2/80
    assert np.max(np.abs(j_hat[~predicted])) / max_j < 1e-12


def test_rollout():
    N = 24
    l = 2*np.pi
    nu = 0
    T = 1
    g = Grid.make(l,N)
    x, y = g.coords
    n0 = 28
    n_steps = [n0*2**i for i in range(4)]
    omega = np.cos(3*(2*np.pi/l)*x+ 2*np.pi/l*y)+ np.cos(2*(2*np.pi/l)*x+ 2*np.pi/l*y)
    psi = poisson_inversion(omega, g).real
    k_max = 2*np.pi/l*((N-1)//3)
    v_max = np.max(np.abs(partial_x(psi,g))+np.abs(partial_y(psi,g)))
    lam = k_max*v_max
    assert all(lam*T/steps <= 0.3 for steps in n_steps)
    omega_j = solve_nse(omega, nu, T, n0, l)
    ds = []
    for steps in n_steps[1:]:
        omega_n = solve_nse(omega, nu, T, steps, l)
        ds.append(np.max(np.abs(omega_j-omega_n)))
        omega_j = omega_n
        if len(ds) > 1:
            assert np.abs((ds[-2]/ds[-1]-16)/16) < 0.05
    assert all(d  > 1e-13 for d in ds)

def test_rollout_stability():
    N = 24
    l = 2*np.pi
    nu = 0
    g = Grid.make(l,N)
    x, y = g.coords
    n_steps = 60
    omega = np.cos(3*(2*np.pi/l)*x+ 2*np.pi/l*y)+ np.cos(2*(2*np.pi/l)*x+ 2*np.pi/l*y)
    psi = poisson_inversion(omega, g).real
    k_max = 2*np.pi/l*((N-1)//3)
    v_max = np.max(np.abs(partial_x(psi,g))+np.abs(partial_y(psi,g)))
    lam = k_max*v_max
    lamdt1 = 0.8 
    lamdt2 = 5.168
    T1 = n_steps*lamdt1/lam
    T2 = n_steps*lamdt2/lam
    omega_1 = solve_nse(omega, nu, T1, n_steps, l)
    omega_2 = solve_nse(omega, nu, T2, n_steps, l)
    assert np.max(np.abs(omega_1)) <= 10*np.max(np.abs(omega))
    assert not(np.max(np.abs(omega_2)) <= 10*np.max(np.abs(omega)))


