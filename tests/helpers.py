from dmhd.spectral import Grid, poisson_inversion, partial_x, partial_y
from dmhd.solvers.nse2d import solve_nse
from dmhd.diagnostics import E, Z
import numpy as np

def drift_helper(omega, l, T):
    N = omega.shape[0]
    assert omega.shape == (N,N)
    g = Grid.make(l,N)
    nu = 0
    psi = poisson_inversion(omega, g).real
    k_max = 2*np.pi/l*((N-1)//3)
    v_max = np.max(np.abs(partial_x(psi,g))+np.abs(partial_y(psi,g)))
    lam = k_max*v_max
    n0 = ((lam*T)/0.25)
    n0 = int(n0)+1
    n_steps = [n0*(2**i) for i in range(6)]
    assert all(lam*T/steps <= 0.3 for steps in n_steps)
    E0 = E(omega, g) 
    Z0 = Z(omega)
    Es = []
    Zs = []
    dEs, dZs = [], []
    for steps in n_steps:
        omega_n = solve_nse(omega, nu, T, steps, l)
        dE = E(omega_n, g)-E0
        dZ = Z(omega_n)-Z0
        dEs.append(dE/E0)
        dZs.append(dZ/Z0)
        Es.append(np.abs(dE)/E0)
        Zs.append(np.abs(dZ)/Z0)
    return (Es, Zs, dEs, dZs, n_steps)

def lam(omega, l, T):
    N = omega.shape[0]
    assert omega.shape == (N,N)
    g = Grid.make(l,N)
    nu = 0
    psi = poisson_inversion(omega, g).real
    k_max = 2*np.pi/l*((N-1)//3)
    v_max = np.max(np.abs(partial_x(psi,g))+np.abs(partial_y(psi,g)))
    return k_max*v_max