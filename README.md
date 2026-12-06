# differentiable-mhd

> **Status:** work in progress. Phase 0 (1D spectral warm-up) is complete. Phase 1 (2D pseudo-spectral solver) is in progress: the 2D Navier–Stokes building blocks are verified, and the MHD coupling is not implemented yet.

A pseudo-spectral solver for 2D resistive MHD in a periodic box (currently NumPy; a JAX port is planned so the solver becomes differentiable), and a Fourier Neural Operator (FNO) surrogate, with a systematic study of where the surrogate fails.

## Roadmap

- [x] **Phase 0: 1D spectral warm-up.** Spectral differentiation, RK4, integrating-factor RK4, 1D Burgers.
- [ ] **Phase 1: 2D solver.** 2D operators and vorticity equation done; Taylor-Green validation, time-step convergence and energy budget remaining.
- [ ] **Phase 2: resistive MHD.** Add the magnetic field / induction equation and validate on standard test cases.
- [ ] **Phase 3: JAX port.** Make the solver differentiable end to end.
- [ ] **Phase 4: FNO surrogate.** Dataset generation, training, and a failure-mode study.
- [ ] **Phase 5: write-up** (`paper/`).

## What is implemented and verified

**1D (Phase 0)**
- Fourier spectral differentiation: first derivative matches the analytic result to ~1e-14 (Nyquist mode zeroed).
- Classical RK4 (4th-order convergence confirmed) and an integrating-factor RK4 that treats diffusion exactly, so the step size is limited by advection rather than diffusion. Plain RK4 goes unstable on stiff problems where IF-RK4 stays accurate.
- 1D viscous Burgers with 2/3 dealiasing, checked against the Cole–Hopf exact solution: observed temporal order ≈ 3.9 and spatial decay rate within ~5% of prediction.

**2D (Phase 1, in progress)**
- Spectral derivatives, Laplacian, Poisson inversion and 2/3 dealiasing mask on a periodic grid.
- Jacobian verified against a hand-derived result; energy and enstrophy conserved to ~1e-16 relative error. Deliberately broken variants (wrong bracket, wrong cutoff, missing mask) fail the tests as expected.
- 2D vorticity solver (`nse2d.py`): linear decay matches the analytic rate and the nonlinear term matches a hand-derived Jacobian.

**Next**
1. Taylor–Green test: nonlinear term at roundoff and decay matching the analytic rate on two domain sizes.
2. Time-step self-convergence on the nonlinear test field (error ratio approaching 16).
3. Energy budget check, dE/dt = −2νZ, with the dealiasing mask on.

## Install

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run nbstripout --install
uv run pytest
```

## Repository layout

| Path | Contents |
|---|---|
| `src/dmhd/` | Solver package |
| `configs/` | Experiment configurations (YAML) |
| `scripts/` | Entry points |
| `notebooks/` | Exploratory analysis (outputs stripped via `nbstripout`) |
| `tests/` | Unit and validation tests |
| `figures/` | Generated figures |
| `paper/` | Write-up |
| `LOGBOOK.md` | Dated development log with validation details |

## License

MIT. See [LICENSE](LICENSE).
