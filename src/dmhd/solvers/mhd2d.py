from dmhd.spectral import Grid, jacobian, poisson_inversion, laplacian
from dmhd.timestep import if_step
import numpy as np

def nonlinear(state, grid):
    """Nonlinear term J(phi, omega), 2/3-dealiased. (coming from advection term)

    u: physical-space field on n x n grid (the real part is taken before squaring).
    Returns a Fourier array: FFT2[J(poission_inversion(omega), omega)], masked to |k| <= n//3.
    Where n is the number of grid points per axis.
    Matches the if_step contract (N takes a physical field, returns a Fourier array).
    """
    omega = state[0]
    psi = state[1]
    j = -laplacian(psi, grid)
    nl0 = jacobian(poisson_inversion(omega, grid), omega, grid) - jacobian(psi, j, grid)
    nl1 = jacobian(poisson_inversion(omega, grid), psi, grid)
    return np.array([nl0, nl1])
