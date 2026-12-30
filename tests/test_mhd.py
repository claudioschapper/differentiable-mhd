import numpy as np
from dmhd.solvers import nse2d
from dmhd.solvers.mhd2d import nonlinear
from dmhd.timestep import if_step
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
