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


def solve_mhd(state0, nu, eta, T, n_steps, l):
    """Evolve 2D incompressible Navier-Stokes in vorticity form on a periodic
    [0, l)^2 box to time T:

        d_t omega = J(phi, omega) + nu * laplacian(omega)

    Conventions:
        omega = d_x v_y - d_y v_x            (vorticity)
        omega = -laplacian(phi)              (Poisson relation)
        v = (d_y phi, -d_x phi)              (divergence-free velocity)
        J(phi, omega) = phi_x omega_y - phi_y omega_x = -(v . grad omega)

    Assumes zero mean flow (k = 0 mode of v is fixed to zero; it is conserved
    and removable by a Galilean shift on a periodic box). No forcing, no friction.

    omega0: real physical-space vorticity on an (n, n) grid.
    Returns the real physical-space vorticity at t = T after n_steps of if_step.
    """
    omega0 = state0[0]
    psi0 = state0[1]
    n = len(omega0[0])
    assert omega0.shape == (n,n)
    assert psi0.shape == (n,n)
    g = Grid.make(l, n)
    h_t = T/n_steps
    omega_hat = np.fft.fft2(omega0) 
    psi_hat = np.fft.fft2(psi0) 
    state_hat = np.array([omega_hat, psi_hat])
    L = np.array([-nu*(g.ky_even_der**2 +g.kx_even_der**2) , -eta*(g.ky_even_der**2 +g.kx_even_der**2)])
    for i in range(n_steps):
        # RHS = L*omega_hat + N(omega): L = -nu|k|^2 (diffusion, integrating factor),
        # N = FFT[+J(phi, omega)] since v.grad(omega) = -J with v = (phi_y, -phi_x)
        state_hat = if_step(state_hat, L, lambda u: nonlinear(u, g), h_t, axes=(-2,-1))

    return np.fft.ifft2(state_hat).real


