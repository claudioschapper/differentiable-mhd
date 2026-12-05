from dmhd.spectral import poisson_inversion
import numpy as np

def E(omega, grid):
    psi = poisson_inversion(omega, grid)
    return 1/2*np.mean((psi*omega).real)

def Z(omega):
    return 1/2*np.mean(omega**2)

def parseval(omega, grid):
    kx = grid.kx_even_der.copy()
    kx[0][0] = 1
    ky = grid.ky_even_der.copy()
    ky[0][0] = 1
    n = grid.N
    return (np.mean(poisson_inversion(omega, grid)*omega), 1/n**4*np.sum(np.abs(np.fft.fft2(omega))**2/(kx**2+ky**2)))

