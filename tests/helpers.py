from dmhd.spectral import Grid, poisson_inversion, partial_x, partial_y, laplacian
from dmhd.solvers.nse2d import solve_nse
from dmhd.solvers.mhd2d import solve_mhd
from dmhd.diagnostics import E, Z, Ch, mspot
import numpy as np

def drift_helper(omega, l, T):
    N = omega.shape[0]
    assert omega.shape == (N,N)
    g = Grid.make(l,N)
    nu = 0
    la = lam(omega, l)
    n0 = ((la*T)/0.25)
    n0 = int(n0)+1
    n_steps = [n0*(2**i) for i in range(6)]
    assert all(la*T/steps <= 0.3 for steps in n_steps)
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

def lam(omega, l):
    N = omega.shape[0]
    assert omega.shape == (N,N)
    g = Grid.make(l,N)
    phi = poisson_inversion(omega, g).real
    k_max = 2*np.pi/l*((N-1)//3)
    v_max = np.max(np.abs(partial_x(phi,g))+np.abs(partial_y(phi,g)))
    return k_max*v_max

def lamex(state, l):
    omega = state[0]
    psi = state[1]
    N = omega.shape[0]
    assert omega.shape == (N,N)
    g = Grid.make(l,N)
    phi = poisson_inversion(omega, g).real
    k_max = 2*np.pi/l*((N-1)//3)
    v_max = np.max(np.abs(partial_x(phi,g))+np.abs(partial_y(phi,g))+np.abs(partial_x(psi,g))+np.abs(partial_y(psi,g)))
    return k_max*v_max


def drift_helper_mhd(state, l, T):
    omega = state[0]
    psi = state[1]
    N = omega.shape[0]
    assert omega.shape == (N,N)
    g = Grid.make(l,N)
    nu = eta = 0
    la = lamex(state, l)
    n0 = (la*T)/0.25
    n0 = int(n0)+1
    n_steps = [n0*(2**i) for i in range(6)]
    assert all(la*T/steps <= 0.3 for steps in n_steps)
    E0 = E(omega, g) + E(-laplacian(psi, g), g)
    Ch0 = Ch(state, g)
    msp0 = mspot(state)
    Es = []
    Chs = []
    msps = []
    dEs, dChs, dmsps = [], [], []
    for steps in n_steps:
        state_n = solve_mhd(state, nu, eta, T, steps, l)
        dE = E(state_n[0], g) +  E(-laplacian(state_n[1], g), g) -E0
        dCh = Ch(state_n, g)-Ch0
        dmsp = mspot(state_n)-msp0
        dEs.append(dE/E0)
        dChs.append(dCh/E0)
        dmsps.append(dmsp/msp0)
        Es.append(np.abs(dE)/E0)
        Chs.append(np.abs(dCh)/E0)
        msps.append(np.abs(dmsp)/msp0)
    return Es, Chs, msps, dEs, dChs, dmsps, n_steps
