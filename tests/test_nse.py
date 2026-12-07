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

@pytest.mark.parametrize("l", [2*np.pi, 3])
@pytest.mark.parametrize("a", [1, 3, 10])
@pytest.mark.parametrize("n_steps", [1, 4, 16])
def test_tg(l, a, n_steps):
    N = 24
    T = 1
    nu = a*(l**2)/(8*np.pi**2)
    g = Grid.make(l, N)
    x, y = g.coords
    omega0 = 2*np.sin(x*((2*np.pi)/l))*np.sin(y*((2*np.pi)/l))
    omega = solve_nse(omega0, nu, T, n_steps, l)
    assert np.max(np.abs(omega - np.exp(-2*((2*np.pi/l)**2)*nu*T)*omega0)) < 1e-14
    modes = np.fft.fftfreq(N, d=1/N)
    mx = np.meshgrid(modes, np.zeros(N), indexing="ij")[0]
    my = np.meshgrid(np.zeros(N), modes, indexing="ij")[1]
    mask = mx**2 + my**2 == 25
    omegar = np.random.default_rng(0).standard_normal((N, N))
    omegar_hat = np.fft.fft2(omegar)*mask
    assert np.count_nonzero(omegar_hat) == 12
    omegar = np.fft.ifft2(omegar_hat).real
    omegar0 = omegar/np.sqrt(np.mean(omegar**2))
    assert np.max(np.abs(laplacian(omegar, g)+25*((2*np.pi/l)**2)*omegar)) < 1e-13
    nu = nu/12.5
    omegar = solve_nse(omegar0, nu, T, n_steps, l)
    assert np.max(np.abs(omegar - np.exp(-25*((2*np.pi/l)**2)*nu*T)*omegar0)) < 1e-14

@pytest.mark.parametrize("l", [2*np.pi, 3])
@pytest.mark.parametrize("n_steps", [1, 4, 16])
@pytest.mark.parametrize("X", [1e-2, 1e-3, 1e-4, 1e-5, 0])
def test_tg_limnu(l, n_steps, X):

    N = 24
    T = 1

    g = Grid.make(l, N)
    x, y = g.coords
    omega0 = 2*np.sin(x*((2*np.pi)/l))*np.sin(y*((2*np.pi)/l))
    modes = np.fft.fftfreq(N, d=1/N)
    mx = np.meshgrid(modes, np.zeros(N), indexing="ij")[0]
    my = np.meshgrid(np.zeros(N), modes, indexing="ij")[1]
    mask = mx**2 + my**2 == 25
    omegar = np.random.default_rng(0).standard_normal((N, N))
    omegar_hat = np.fft.fft2(omegar)*mask
    omegar = np.fft.ifft2(omegar_hat).real
    omegar0 = omegar/np.sqrt(np.mean(omegar**2))

    k1 = 2*(2*np.pi/l)**2
    k2 = 25*(2*np.pi/l)**2
    nu1, nu2 = X/(k1*T), X/(k2*T)
    omega1 = solve_nse(omega0, nu1, T, n_steps, l)
    omega2 = solve_nse(omegar0, nu2, T, n_steps, l)
    dev1 = np.max(np.abs(omega1 - omega0))
    dev2 = np.max(np.abs(omega2 - omegar0)) 
    if X != 0:
        assert np.abs(dev1/(X*np.max(np.abs(omega0)))-1) < X 
        assert np.abs(dev2/(X*np.max(np.abs(omegar0))) - 1) < X 
    else:
        assert dev1 < 1e-14
        assert dev2 < 1e-14
