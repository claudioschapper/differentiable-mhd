from dmhd.spectral import poisson_inversion
import numpy as np

def E(omega, grid):
    psi = poisson_inversion(omega, grid)
    return 1/2*np.mean((psi*omega).real)

def Z(omega):
    return 1/2*np.mean(omega**2)

def parseval(omega, grid):
    """Cross-check of E's real-space and spectral forms.

    Returns (mean(psi*omega), N^-4 * sum_{k != 0} |omega_hat|^2 / |k|^2), which
    agree for unnormalised fft2 (Parseval) with psi = poisson_inversion(omega).
    Both are 2E, so this is a consistency test of poisson_inversion and the
    k-grid, not a source of E.

    omega is first projected onto the Galerkin subspace: the 2/3 mask is
    applied and the k = 0 mode is zeroed (psi has no mean, so omega_hat[0,0]
    would add |omega_hat_0|^2 to the spectral side only). Inputs outside the band
    or with a nonzero mean are therefore NOT detected by this function.
    The k = 0 entry of |k|^2 is set to 1 only to avoid 0/0; it multiplies 0.

    The first element is complex (imaginary part ~ roundoff for real omega), so
    assert on the absolute value of the difference to cover both parts.
    """
    omega_hat = np.fft.fft2(omega)*grid.mask_twothirds
    omega_hat[0,0] = 0
    omega = np.fft.ifft2(omega_hat)
    kx = grid.kx_even_der.copy()
    kx[0][0] = 1
    ky = grid.ky_even_der.copy()
    ky[0][0] = 1
    n = grid.N
    return (np.mean(poisson_inversion(omega, grid)*omega), 1/n**4*np.sum(np.abs(np.fft.fft2(omega))**2/(kx**2+ky**2)))

