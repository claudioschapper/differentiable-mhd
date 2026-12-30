# Logbook

## 2026-10-10 / 2026-10-11
Goal: 1D heat equation, pseudo-spectral, vs analytic solution.
- Spectral first derivative (`diffspec`) done: matches analytic to ~1e-14, Nyquist mode zeroed.
- Bugs hit: `N/2` float used as index, missing factor of i, negative wavenumbers had wrong sign.
- Tests: exactness over N and k, Nyquist, convergence on exp(sin x). All green.
- Convergence plot of exp(sin x) saved to figures/convergence_exp_sin.png.
NEXT: second derivative multiplier (-k^2, decide Nyquist), RK4 in timestep.py, heat equation vs exp(-nu k^2 t) sin(kx).

## 2026-10-13
Goal: 1D heat equation, pseudo-spectral + RK4, verified against the analytic solution.
- `diffspec_gen(v, m)`: general order-m derivative. Nyquist slot zeroed for odd m only. For even m, (ik)^m is even in k, so +N/2 and -N/2 agree and nothing is biased; keeping the mode is correct. Test: (-1)^j under m=2 returns -(N/2)^2 v.
- `rk4_step(f, t, y, h)` in timestep.py. Verified on y' = lam*y (lam = -1..-5): fitted order 4.02-4.12. On y' = t^3 the error is at roundoff (<1e-16), so the stage times are right.
- `solve_heat` (evolves u_hat, diagonal RHS -nu k^2 u_hat): matches e^(-nu t) sin x + 0.5 e^(-9 nu t) sin 3x below 1e-12 (n_steps=1000, N=32). Mean conserved, imaginary part of the final ifft ~5e-17. Fitted time order 4.06.
- Bug hit: order fit gave slope -4 because I regressed against n_steps/N instead of h = T/n_steps. A slope of exactly -p means the x-axis is inverse to the step.
- Tooling lesson: editing files on disk while VS Code held unsaved buffers caused a save conflict and an overwritten LOGBOOK. Save/close tabs first.
- RK4 stability verified on heat (notebooks/2026-10-13-heat-stability.ipynb): measured per-step Nyquist growth = R(z) to 7e-16; h_crit = 2.7853/(nu (N/2)^2) = 0.1088 (N=32, nu=0.1), growth there = 1 to ~1e-14. Blow-up runs match eps*R^n with the same roundoff seed eps ~ 7e-17; h = 0.111 (just above h_crit) only reaches 5e-3 by T=40, so "bounded at finite T" does not prove stability.
- test_timestep now asserts y' = 10y matches e^10; mean-conservation tolerance loosened to 1e-12.
NEXT: integrating-factor RK4 in timestep.py (h_crit ~ 1/(nu N^2) is the stiffness it removes); then 1D Burgers with/without 2/3 dealiasing.

## 2026-10-17
Goal: integrating-factor RK4 (`if_step` in timestep.py), verified before any Burgers work. Source: Trefethen, Spectral Methods in MATLAB, Ch. 10 (Program 27); Kassam & Trefethen 2005 is the ETDRK4 follow-up, not read yet.
- Derivation (interaction picture): for u_hat_t = L u_hat + N(u_hat), set U = e^{-Lt} u_hat. Then U_t = e^{-Lt} N(e^{Lt} U), so L drops out of the linear part and RK4 only sees N. Stages need e^{L dt/2} and e^{L dt}. Convention chosen: L on the right-hand side, E = exp(L dt/2) with entries <= 1 (no positive exponentials, so no overflow for diffusion). Physical meaning: E is the exact viscous damping over half a step, so dt is limited by the nonlinear timescale (advective CFL), not by 1/(nu k_max^2).
- Derivation errors caught on the way: missing dt factors, wrong sign in the exponentials, missing the factor 2 on the middle RK4 weights, reusing a stage value instead of the new one.
- Implementation checks (tests/test_timestep.py):
  - `NoNonlinear`: N = 0, nu k_max^2 dt ~ 1e3 (plain RK4 would blow up) -> matches exp(L dt) u_hat to 1e-14.
  - `NoLinear`: L = 0, N = w^2 -> agrees with `rk4_step` to 1e-14 over 100 steps (this caught a missing N() call on stage a4).
  - `test_order`: Bernoulli y' = -lam y + mu y^2, lam=5, mu=1, y0=1, T=1, exact y = 1/(mu/lam + (1 - mu/lam) e^{lam}) from z = 1/y (z' = lam z - mu, linear). This is the only test that exercises the E-powers on the nonlinear stages, since the other two have E = 1 or no stages. Error ratios per halving give observed order 3.83, 3.92, 3.96, 3.98 (n = 10..160), approaching 4 from below. The 5% tolerance on log-ratio passes at the coarsest pair with little margin (3.83 -> ratio 14.2); do not tighten it.
- Bugs hit: `np.max` on a complex array compares lexicographically, not by magnitude, so it silently ignored most of the error (use `np.abs` first); in the NoLinear loop `u` was overwritten before being compared with the `rk4_step` output (stale-state comparison).
- Not done yet: stiff check in the Bernoulli problem (lam=100, dt=0.05, lam*dt=5 beyond RK4's ~2.8 limit; assert bounded and accurate for `if_step`, unstable for `rk4_step`; no order assertion since order reduction at large lam*dt is expected). This is the miniature of the logbook figure.
- Committed: bf1980a (timestep: integrating-factor RK4 with linear, nonlinear and order tests).
NEXT: stiff Bernoulli check; `burgers.py` (L = -nu k^2 on the layout of `wavenumbers(n)`, dealias the product with the 2/3 mask, take .real before squaring, Cole-Hopf initial condition checked against the setup before running dynamics); dt-convergence (slope 4), then spatial convergence on log-linear axes. No 2D until that plot is exponential.

## 2026-10-19
Goal: close out timestep.py with a stiff check of `if_step` against plain `rk4_step`.
- `test_stability_and_blowup`: Bernoulli y' = -lam y + mu y^2 with lam = 70, mu = 1, dt = 0.05 (n_steps = 20), so lam*dt = 3.5, past RK4's real-axis limit of ~2.8 (|R(-3.5)| ~ 2.7 per step). Asserts `if_step` is within 1e-3 relative error of the exact solution and that `rk4_step` is more than 10x off.
- Measured: `if_step` relative error ~5e-4 at t = 3 dt. My first tolerance of 1e-10 failed. It assumed roundoff-level error, but this is truncation error of the nonlinear stages at lam*dt = 3.5, where the O(dt^4) constant grows with (lam dt)^p. The stepper was fine and the tolerance was wrong, so tolerances should come from a printed measurement, not a guess.
- Comparing against the exact value at T = 1 is meaningless here: y(1) ~ e^-70 ~ 4e-31, so any stepper that returns ~0 passes. Compare relative error at early times, where y is still O(1e-2..1).
- RK4's failure is partly the quadratic term, not only linear instability: once the amplified mode pushes y past lam/mu = 70, mu y^2 takes over. Written as `not (err <= 10)` so a nan from overflow still counts as failure.
- Limits of the test: the loop runs 4 iterations and the `i > 2` guard means both assertions fire once, at t = 3 dt. It shows accuracy and RK4 failure at one point, not boundedness to T = 1. The 1e-3 tolerance is only ~2x above the measured error; it is a regression guard, do not tighten it. n_steps = 20 fixes lam*dt = lam*T/n_steps, so changing it moves the stiff regime.
- 23 tests pass (`uv run pytest`).
NEXT: `burgers.py`. Periodic [0, 2 pi), u_t = -u u_x + nu u_xx, nu ~ 0.1, N ~ 64. Exact Cole-Hopf reference with theta(x, 0) = 1 + a cos x, 0 < a < 1 (start a ~ 0.5); derive u = -2 nu theta_x / theta at general t by hand and check periodicity and the PDE before coding. Check the t = 0 round trip through fft/ifft, plot |u_hat(k)| of the exact IC to confirm it reaches roundoff before the 2/3 cutoff. Then dt-convergence (slope 4), spatial convergence on log-linear axes, and the RK4-vs-IF stability figure on Burgers.

## 2026-10-20 .. 2026-10-22
Goal: 1D viscous Burgers (`solvers/burgers.py`), verified against an exact solution, as the Phase 0 deliverable.

### Advective term
- Conservative form: u u_x = (u^2/2)_x, so N_hat(k) = -i k * FFT[u^2/2](k), 2/3-masked. The product is formed in physical space and the derivative applied afterwards in Fourier space, so `ik` never multiplies `u` itself. This fits the `if_step` contract (N takes a physical field, returns a Fourier array) with one forward FFT per stage; the non-conservative u*u_x would need three extra transforms to get u_x from u alone.
- Mask and derivative are both diagonal in k and commute; the mask goes on the transform of the product. `.real` is taken before squaring so a drifting imaginary part cannot feed back.
- k[0] = 0 exactly, so N[0] = 0 for any field: N is a flux divergence, hence the mean of u is conserved to roundoff. The non-conservative form only conserves it approximately, since aliasing breaks the discrete equivalence.

### Exact reference (Cole-Hopf)
- u = -2 nu theta_x / theta solves Burgers exactly when theta solves the heat equation, so theta(x, 0) = 1 + a cos x evolves as theta = 1 + a cos x e^{-nu t} (mode k = 1, so the decay is e^{-nu k^2 t} = e^{-nu t}), giving u = 2 nu a sin x e^{-nu t} / (1 + a cos x e^{-nu t}).
- 0 < a < 1 keeps theta > 0 (the heat equation only damps), so u never blows up; u is the derivative of a periodic log, so its mean is exactly zero. a is the steepness knob: as a -> 1 theta nearly vanishes at x = pi and a front forms there, with width set by nu. Small-a limit: u ~ 2 nu a sin x e^{-nu t}, satisfying u_t = nu u_xx with the nonlinear term O(a^2).
- theta_x is differentiated BY HAND, not spectrally. If the reference used `diffspec`, an error in the derivative code would appear on both sides of the comparison and cancel. Same principle as z = 1/y in the Bernoulli test. Only u_exact(x, 0) and u_exact(x, T) are needed, not all t.
- The solver stays general (takes an `initial` array); only the reference is specific to theta_0 = 1 + a cos x.

### Diagnostics before any dynamics (tests/test_burgers.py)
- `test_u_exact`: finite-difference residual u_t + u u_x - nu u_xx at one point (h = 1e-4 first derivatives, 1e-3 second). Measured 7.23e-10, tolerance 1e-8. Finite differences, not analytic derivatives, so the test does not reuse the derivation it is checking.
- `test_N`: u = sin x gives -(u^2/2)_x = -1/2 sin 2x. Checks sign, the factor 1/2, the wavenumber layout, and that mode 1 feeds mode 2. Imaginary part also asserted zero.
- `test_N_mean`: field with a nonzero mean, N[0] == 0 exactly (not approximately).
- `test_exact_spectrum`: |u_hat[0]| at roundoff and |u_hat[n//3]|/max = 3.6e-12. The spectrum decays like k r^k with r = (1-sqrt(1-a^2))/a ~ 0.27 for a = 0.5, so at n = 64 the tail is ~1e-11 (NOT roundoff) and n = 96 is needed for the dt study to have no spatial floor.
- `test_aliasing`: u = cos(21x) (the top kept mode at n = 64). The product has content at k = 42, which aliases to -22, outside the mask. Correct framing: the 2/3 rule works on band-limited input, so the test feeds a mode INSIDE the mask and checks its alias is removed, rather than feeding a mode above n/3.
- `test_dynamics`: n = 96, nu = 0.1, a = 0.5, T = 1. Error 2.6e-15 at 200 steps, 1.5e-15 at 400: at the roundoff floor and not time-limited.

### dt-convergence (scripts/burgers_dt_convergence.py, figures/burgers_dt_convergence.png)
- n = 96, nu = 1, a = 0.5, T = 1, n_steps = 4..64. Errors 2.98e-5 .. 9.64e-10; observed orders 3.44, 3.71, 3.85, 3.92; fitted slope on the last three points 3.886. Approaches 4 from below, as in the Bernoulli test, and the finest point is far from roundoff so no plateau contaminates the fit.
- nu = 0.1 is useless as an order test: the amplitude is 2 nu a, so the problem is nearly linear, the integrating factor handles the linear part exactly, and every step count lands on the roundoff floor. nu = 1 raises the amplitude to 1 and is the first real test of the nonlinear stages. Larger errors at nu = 1 are therefore expected, not a regression.
- The spectrum depends only on `a`, not nu, so n = 96 keeps the spatial error negligible in both cases.

### Tolerance mistakes worth not repeating
- Every threshold here was set from a printed measurement, after three failures from guessed ones: 1e-10 on the stiff Bernoulli check (truncation error, not roundoff); 1e-17 then 1e-14 on the exact spectrum; 1e-14 on the aliasing noise (cos(21x) carries ~1e-14 of phase noise at argument ~132, the unnormalised FFT sums 64 of them, and the derivative scales by |k| up to 21, giving ~1e-13).
- Two test-shape bugs caught by inspection: `np.all(u_mask[22:43]) == 0` collapses the slice to one bool before comparing, so it only asserted that at least one slot was zero (it did still fail with the mask removed, but a mask zeroing one slot of 21 would have passed); and the second dynamics run called `solve_burgers` with `n_steps` instead of `2*n_steps`, so the step-doubling check tested nothing.
- Committed: f824e72 (burgers + tests), 05971cc (convergence script + figure).
NEXT: spatial convergence. Fix dt small enough that time error is below 1e-12 (nu = 0.1 with ~200 steps), vary n = 8, 12, 16, .., and plot max error vs n on log-LINEAR axes. Expect a straight falling line of slope ln r ~ -1.3 per mode for a = 0.5, flattening at ~1e-14 around n ~ 60. Then the IF-vs-RK4 stability figure on Burgers, and only then Phase 1 (2D grid, Poisson inversion with k = 0 explicit, Jacobian on an analytic pair, energy/enstrophy conservation at nu = 0).

## 2026-10-22 (spatial convergence)
Goal: spatial convergence of the Burgers solver, checked against a predicted decay rate rather than just "it goes down".
- Setup (scripts/burgers_spatial_convergence.py, figures/burgers_spatial_convergence.png): nu = 0.1, a = 0.5, T = 1, n_steps = 200 fixed so time error stays ~1e-15; n = 8, 16, .., 96. Plotted on log-LINEAR axes: spectral error is exponential in n, not a power of n, so there is no "order", only a decay rate.
- Prediction: if u is analytic in the strip |Im x| < y0, its Fourier coefficients decay like exp(-y0 |k|), and the truncation error at cutoff k_max scales like exp(-y0 k_max). u = -2 nu (ln theta)_x is singular where theta vanishes; with theta = 1 + a' cos x and x = pi + i y, cos(pi + i y) = -cosh y, so the zero is at cosh(y0) = 1/a' with a' = a e^{-nu t}. y0 is also the width of the front in x: a -> 1 sharpens it, y0 -> 0 and the required n diverges.
- Result: fitted decay rate 0.478 per unit n (natural log, fit on n >= 16 with errors above 1e-12). Prediction y0(T)/3 = 0.477. Ruled out: y0(0)/3 = 0.439 (8% off) and the full band y0/2 ~ 0.66-0.72.
- So the 2/3 mask sets the effective cutoff (k_max = n/3, not n/2): the solver resolves exactly the modes the dealiasing rule says it should.
- Correction to my own advice: I said to use y0 at t = 0, as the least smooth moment. Wrong. The error is measured at T, so it is the truncation tail of u(T). Two reasons: viscosity smooths the solution (a' shrinks, the singularity retreats from the real axis, y0 grows from 1.32 to 1.43); and truncation error made early sits at k ~ n/3 ~ 20, where the integrating factor damps it by e^{-nu k^2 t} = e^{-40 t}, so only recent error survives. The error is slaved to the current solution, not the initial condition.
- The third-digit agreement (0.2%) is partly luck: the true tail is ~ k r^k with a polynomial prefactor and the fit window shifts the number. The honest claim is agreement within ~5%, which is the test tolerance. It still rejects the t = 0 value and the full-band alternative.
- Floor at ~2.6e-15 for n >= 72, the same value as test_dynamics: roundoff, no information about the rate. Error at n = 64 is 1.3e-14.
- `test_spatial` (tests/test_burgers.py): asserts error at n = 64 < 1e-13, at least 4 points in the fit window (so polyfit cannot silently fit two), and |y0(T)/3 - rate|/rate < 5e-2. The n = 64 check sits after the loop so it fails loudly if 64 drops out of the grid.
- Committed: 4373725.
NEXT: stability figure (scripts/burgers_stability.py). Same Burgers problem, nu = 0.1, n = 64, so nu k_max^2 = 102.4 with k_max = n/2 (L acts on all modes, only N is masked). Choose dt with nu k_max^2 dt ~ 5 (about 20 steps to T = 1), past RK4's real-axis limit of 2.785. Plain RK4 on the full RHS L u_hat + N via rk4_step should blow up from a roundoff seed at |R(-5)| ~ 13.7 per step; IF-RK4 should stay accurate. Plot max|u_hat| vs t with the predicted growth line overlaid. Then Phase 1.

## 2026-10-22 (stability figure)
Goal: the figure that justifies the integrating factor — plain RK4 vs IF-RK4 on the same Burgers problem at the same step. Phase 0 deliverable complete.
- Setup (scripts/burgers_stability.py): nu = 0.1, a = 0.5, n = 64, T = 1, n_steps = 20 so dt = 0.05. k_max = 32 (L acts on all modes; only N is masked), so nu k_max^2 dt = 5.12, past RK4's real-axis stability limit of 2.785. Plain RK4 steps the full RHS L u_hat + N(ifft(u_hat)) through `rk4_step`; both runs use the SAME masked `N`, so the only difference between them is the treatment of L.
- figures/burgers_stability.png: amplitude and max-error vs t. IF-RK4 error flat at ~3e-11 for the whole run; plain RK4 climbs from roundoff and crosses the solution's size near t = 0.75, reaching 2.8e3 by t = 0.9.
- figures/burgers_stability_modes.png is the stronger result. Tracking |u_hat_k| per step for k = 32, 31, 30 gives measured growth 15.251, 11.460, 8.523 against predicted |R(-nu k^2 dt)| = 15.251, 11.460, 8.523 — three decimals, over 14 decades, with no bend. So the blow-up is EXACTLY the linear amplification of the grid-scale diffusion modes, not the nonlinearity and not aliasing.
- Why those lines never bend: the 2/3 mask kills N for |k| > 21, so modes 30-32 receive no nonlinear forcing and evolve under RK4 on the linear term alone at every amplitude. The solution blows up only because their huge u^2 content feeds back into the unmasked modes through `u.real`.
- The max-norm error fit (12.9-13.7 depending on the window) is NOT the number to quote: it mixes modes with different growth rates plus a pre-asymptotic plateau at RK4's own truncation error (~1e-10, same as IF-RK4's), so the fastest mode only dominates late. Per-mode tracking is the right diagnostic; the max-norm curve is the visual story.
- Mistake worth not repeating: my first blow-up guard tested max|u_hat| BEFORE the step and skipped stepping above 1e10. That cannot work here — the last step jumped 5.6e4 -> 3.8e35 in one step, because once u is large RK4 iterates the quadratic through its stages (k1 ~ u^2, k2 ~ u^4, k3 ~ u^8, k4 ~ u^16), so growth stops being ~15x per step and becomes a power law. A guard must test the RESULT of a step and discard it, not the input. The class of bug: a threshold on the input of an operation that amplifies super-exponentially.
- Two latent bugs found by inspection: the IF recording sat below a `continue`, so after RK4 blew up `errs_if` kept its np.zeros value and would have dropped to the log floor; and `ts = dt*np.arange(n_steps)` stopped at 0.95, so the run never reached T.
- The point, in scaling terms: plain RK4 needs dt < 2.785/(nu k_max^2) = 0.027 here (>= 37 steps), and that bound scales like 1/n^2 — at 256^2 in 2D the diffusion term alone would dictate the step. IF-RK4's limit is advective, dt ~ 1/(|u|_max k_max) ~ 1/n. That gap is why the integrating factor is in the solver.
- Committed: 73eb38b.
NEXT: Phase 0 is done (spectral derivative, RK4, heat, IF-RK4, Burgers with dt- and spatial-convergence and the stability figure). Phase 1: 2D grid and wavenumbers; Poisson inversion psi_hat = omega_hat/k^2 with the k = 0 mode set explicitly to zero; the Jacobian J(psi, omega) tested against an analytic pair; then nu = 0 with dealiasing must conserve energy and enstrophy to roundoff. Taylor-Green, then decaying turbulence with the k^-3 enstrophy cascade. Optional small test: mirror test_stability_and_blowup on the PDE (same dt, assert IF accurate and plain RK4 not, nan-safe).

## 2026-11-05 .. 2026-11-07
Goal: Phase 1, step 1. The 2D spatial operators (grid, d/dx, d/dy, Laplacian, Poisson inversion, 2/3 mask), each verified alone before any time stepping or the Jacobian. A time stepper hides RHS bugs.

### Grid (src/dmhd/spectral.py)
- Wavenumbers are k = 2 pi m / L. Periodicity fixes the spacing 2 pi / L. The grid fixes which N integers m can be told apart: at x_j = jL/N the phase is 2 pi m j / N, L cancels, so m and m + N agree at every grid point. `fftfreq(N, d=L/N)` returns m/L, hence the 2 pi. kx, ky are labels of the fft2 output slots, set by geometry only, never by the data.
- `meshgrid(..., indexing="ij")` puts x on axis 0, matching fft2. meshgrid returns a TUPLE of arrays; the first version stored the whole tuple.
- Odd derivatives use the Nyquist-zeroed array, the Laplacian and Poisson the full one (k^2 is even and real, so the Nyquist mode stays consistent).
- `Grid` is a frozen dataclass (`eq=False`) built by the classmethod `Grid.make(L, N)`; every array has `writeable = False`. Frozen blocks reassigning fields; the flag blocks in-place writes into the arrays, which frozen alone does not.
- Why it ended up frozen: the first version kept the wavenumbers as module-level globals, and `poisson_inversion` did `kx = kx_even_der; kx[0][0] = 1`. That is an alias, not a copy, so the first call silently changed k = 0 for every later `laplacian` call. Read-only arrays turn that class of bug into an exception.
- Other bugs on the way: two functions both named `partial_x` (the second, the y-derivative, silently replaced the first); `.copy` without `()` stored the method; the odd-derivative block assigned to the `*_even_der` names, overwriting them; field declared as `wavesood`, passed as `wavesodd`.
- Poisson inversion solves -lap psi = u (psi_hat = u_hat / k^2), matching omega = -lap psi. k = 0 is set to zero on a local copy, so the output has zero mean (the mean of psi is arbitrary: only grad psi enters the velocity).
- The operators return the complex ifft2 output, no `.real` inside, so tests can see the imaginary part. Open: take `.real` once, checked, on the physical-space nonlinear term.

### Tests (tests/test_spectral.py, 40 passing)
- `test_2d_derivatives`: f = sin(3x) cos(y), analytic d/dx, d/dy, lap to 1e-11 for L in {2pi, 4pi, 8pi}, N in {28, 30, 32}. Not symmetric in x and y, so an axis swap would be an O(1) error.
  - The test function must be periodic on the box. L = 5 or L = 1 cuts sin(3x) mid-period; the periodic extension jumps, coefficients decay like 1/k, and the spectral derivative has O(1) errors that do not shrink with N. Nothing to do with the code.
  - N = 20, L = 8 pi failed with error 5.000: sin(3x) is mode m = 3L/(2 pi) = 12 > N/2 = 10, which aliases to 12 - 20 = -8, i.e. wavenumber 2 instead of 3, and the max difference is 3 + 2. Under-resolution, not a bug. Resolution is a statement about m: need |m| < N/2, i.e. N > 2L/lambda. N alone means nothing until L is attached.
- `test_poisson_mean`: f = c + sin(2 pi 2x/L) cos(2 pi 3y/L) + 0.5 cos(2 pi x/L), c = 1.7. Asserts -lap(P f) = f - c, -P(lap f) = f - c, mean(P f) = 0. Nonzero mean on purpose (a zero-mean field would hide the k = 0 handling); different modes in x and y so nothing cancels by symmetry. First version failed with a CONSTANT error ~2.7 = 2 max|f - c| at every L and N: the test expected the opposite sign. Error/expected = 2 names the bug class (sign) before reading any code. The code was right; the test was wrong.
- `test_imaginary`: random real field (every mode, including Nyquist); imaginary part of all four operators < 1e-12. Smooth test fields never touch Nyquist, so they cannot check the zeroing.
  - Control: pointing `partial_x` at the unzeroed array gave O(1) imaginary parts, 5.1, 2.6, 1.3 at L = 2pi, 4pi, 8pi. Halves with L because k_Nyq = (N/2)(2 pi / L).
  - Why: a real field has f_hat(-m) = conj f_hat(m). The Nyquist slot pairs with itself, so f_hat there is real, and i k_Nyq f_hat is purely imaginary unless k_Nyq = 0. On the grid: the derivative of (-1)^j is -sin(pi j) times a constant, zero at every grid point.
- `test_mask_count`: (2M + 1)^2 kept modes, N in {14, 28, 30, 32}. N = 30 is the case where N/3 is an integer.
- `test_mask_symmetry`: mask[ix_(-i mod N, -j mod N)] == mask.

### 2/3 mask
- Square mask |mx| <= M and |my| <= M on INTEGER mode numbers (not k, so it does not depend on L). The 2D DFT is separable and each axis wraps mod N independently, so the per-axis condition is the right one.
- M = (N - 1)//3, the largest integer strictly below N/3. Two kept modes with |m| <= M multiply into |m| <= 2M, which wraps to 2M - N; that must lie outside the kept band, so N - 2M > M. With "<= N/3" at N = 30: 10 + 10 = 20 wraps to -10, which is kept, so the top mode gets aliasing error. Nyquist is excluded automatically (N/2 > M).
- The square mask keeps corners up to |k| = sqrt(2) N/3, so it is anisotropic. Fine for correctness; E(k) shell sums must stop at N/3.
- Symmetry: a real 0/1 mask with mu(-m) = mu(m) maps conjugate-symmetric spectra to conjugate-symmetric spectra, so real fields stay real (paired terms add to 2 Re(...)). An asymmetric mask leaves a lone e^{i theta} term, which is complex. The index test checks mu(-m) = mu(m) directly, which implies realness, so no separate operational test on the array. That becomes worth having once the Jacobian applies the mask, because then it tests the application code.
- Bugs on the way: `fftfreq(N, d=L/N)` for mode numbers gave m/L, not m (units; `d=1/N` gives integers); Python `and` on arrays raises "ambiguous truth value" (needs `np.logical_and` or `&` with parentheses).
- Test-shape bugs: `(np.arange(N) - N) % N` is the identity, not the mirror; two 1D index arrays pick a diagonal, not a grid (needs `np.ix_`); `sym.all() == mask.all()` is False == False and passes for ANY mask. Same class as `np.all(slice) == 0` in the Burgers entry: reducing to one bool before comparing. A test that has only ever passed proves nothing; break the code on purpose once.
- Committed: 1941caf (branch phase1-2d-operators).
NEXT: (1) Restore the immutability test: `pytest.raises(FrozenInstanceError)` on `g.N = 5`, `pytest.raises(ValueError)` on an array write, in SEPARATE `with` blocks, plus a loop asserting `flags.writeable` is False on every array field including `mask_twothirds`. (2) Jacobian J(psi, omega) = psi_x omega_y - psi_y omega_x: derivatives spectrally, product in physical space, fft, mask the product. Decide the interface (physical or spectral in/out) and where `.real` is taken. Test A: hand-derived J for a NON-proportional pair with mixed x, y dependence and |m| well below N/3 (derive by hand first). Test B: <psi J> = <omega J> = 0 to ~1e-14 for random fields band-limited to M (energy and enstrophy conservation of the nonlinear term). Controls: mask off with content up to N/2 must fail; cutoff "<= N/3" at N = 30 must fail. Not Taylor-Green yet: omega is proportional to psi there, so J vanishes identically.

## 2026-11-08 (stepper transform, 2D)
Goal: make `if_step` safe for 2D before any 2D PDE uses it.
- Problem: `if_step` called `np.fft.ifft`, which transforms the LAST AXIS ONLY. On an N x N array it returns the right shape and a plausible wrong field, so nothing raises. Linear-only tests cannot see it (L acts in Fourier space, N is never called with real content), and a Jacobian test calls N directly, bypassing the stepper. Class of bug: a dimension-specific transform hidden inside a generic routine.
- Fix: `np.fft.ifftn` in all four stages. `ifft2` would have broken the 1D Burgers solver, whose tests are now the regression suite for the stepper; they pass unchanged (7 passed).
- Caveat: `ifftn` transforms ALL axes. Fine for one field. A stacked state (omega, psi_B) of shape (2, N, N) would be transformed across the field axis too. Decide before Phase 2: transform only the spatial axes, or pass the transform in.
- Test (`test_recordingN`, tests/test_timestep.py): N is a spy that appends each argument it receives and returns zeros, so with N = 0 every stage input is known in closed form. Asserts: exactly 4 calls; call 1 = ifft2(u_hat), calls 2 and 3 = ifft2(E u_hat), call 4 = ifft2(E^2 u_hat); and the returned step = E^2 u_hat. Setup: N = 24, L = 2 pi, random N x N field (so a one-axis transform gives an O(1) error), nonuniform L = -(kx^2 + ky^2) from the Grid. The reference uses `ifft2`, not `ifftn`, so a shared bug cannot cancel. All tolerances 1e-12.
- Control: with `ifft` restored in `if_step`, the test fails at call 1 with max error 16.164224170535206 (O(1), not roundoff); the call-count assert passes, so the failure is the transform and not the number of calls. With `ifftn` all 6 tests in test_timestep.py pass. The control was run on the final version of the test (dt = 1e-5). The error is identical to the one at dt = 0.1 because call 1 sees ifft(u_hat) with no E in it, so it does not depend on dt.
- dt: first 0.1, then 1e-5. At 0.1 the top modes have E ~ e^-14, so only low modes distinguish E from E^2. At 1e-5 all modes have E ~ 1, and the E vs E^2 difference is still ~1e-5 or larger, far above the 1e-12 tolerance.
- Also: `Grid.make` now asserts even N (the Nyquist slot N//2 is only the Nyquist mode for even N).
- Committed: (hash)

## 2026-11-08 .. 2026-11-09 (Jacobian)
Goal: the nonlinear term J(psi, omega), verified against a hand-derived result before it enters any solver.

### Convention (derived on paper, no test can check this part)
- v = (psi_y, -psi_x), omega = curl v = d_x v_y - d_y v_x = -lap(psi). With J = psi_x omega_y - psi_y omega_x one gets J = -(v . grad) omega, so the vorticity equation is omega_t = J(psi, omega) + nu lap(omega).
- Physical check: omega = f(psi) gives J = f'(psi) (psi_x psi_y - psi_y psi_x) = 0; streamlines and vorticity contours coincide, so nothing is advected.
- A global sign error in the CONVENTION is invisible to every test here: antisymmetry and conservation hold for either sign. Test A pins J to its DEFINITION only.

### Interface
- `jacobian(psi, omega, grid)` in spectral.py (the MHD bracket reuses it): physical real fields in, masked Fourier array out. Matches the `if_step` contract. Built from the tested `partial_x`/`partial_y`; `.real` taken on the four derivatives before multiplying. The redundant transforms (each derivative does its own fft2/ifft2) are accepted for now: correctness first, and JAX will fuse them.
- Bug on the way: the first version did `temp[grid.mask_twothirds]`, boolean indexing, which SELECTS the kept entries of the PHYSICAL-space product and returns a flat array (225 = (2M+1)^2 for N = 24, visible in the traceback). The mask is indexed by Fourier mode slot, so it must zero entries of the Fourier array, not select from physical space. Class of bug: a mask applied in the wrong space with the wrong operation. The tell was the shape in the error.

### Test A (tests/test_spectral.py::test_jacobian)
- Pair: psi = sin(2x) cos(y), omega = cos(x) sin(3y), N = 24 (M = 7), chosen non-proportional, both depending on x and y, inputs |m| <= 3, so J sits well inside the kept band and the test isolates the formula from aliasing and masking (Test B's job).
- Hand derivation (product-to-sum): J = 5/8 [cos(x-2y) + cos(3x+4y) + cos(3x-4y) + cos(x+2y)] + 7/8 [cos(3x-2y) + cos(3x+2y) + cos(x+4y) + cos(x-4y)]. Highest mode (3, 4); no cancellation between the two products; 16 distinct Fourier modes. J(0,0) = 6, but that only exercises the first product (psi_y = 0 there), so a second reference was added.
- Direct closed form: J = 6 cos2x cos x cos y cos3y - sin2x sin x sin y sin3y. Asserted equal to the mode sum on the whole grid in pure NumPy: this audits the reference itself, independent of any spectral code, so a failure of the main comparison can be blamed on code and not on my algebra.
- Assertions: max |ifft2(J_hat).real - J_ref| < 1e-12; max |ifft2(J_hat).imag| < 1e-13 (the mask application keeps the field real); reference vs direct formula < 1e-13; antisymmetry J(omega, psi) = -J(psi, omega) < 1e-13.
- Control: with the sign flipped (`-jacobian`), the first assertion fails with max error 12.000000000000016 = 2 max|J|, since max|J| = 6. Without the flip, 41 tests pass in test_spectral.py.
- Tolerances: the first thresholds were guesses; the measured error was 7.99e-15 against a threshold of 1e-15. 1e-14 would leave about 25% margin, which is fragile across NumPy and platforms, so the three tight ones were loosened to 1e-13. A real bug here is O(1), so 1e-13 loses nothing.
- Not done: the kx/ky swap control, and the exact-spectrum check (16 nonzero modes at N^2 c / 2). The mask is not exercised by this pair on purpose.
- Committed: (hash)
## 2026-11-09 (Jacobian conservation, Test B)
Goal: the nonlinear term conserves energy and enstrophy exactly on the grid, with controls showing the test can fail.

### What is tested
- E = 1/2 <psi omega>, Z = 1/2 <omega^2>; dE/dt = <psi omega_t> (-lap is self-adjoint), so the nonlinear contribution is <psi J(psi, omega)>, and dZ/dt gives <omega J(psi, omega)>. These are exactly the integrals the test checks. The weights are the functional derivatives, dE/domega = psi, dZ/domega = omega.
- Why they vanish: int f J(g, h) is cyclic in (f, g, h) (write J(g, h) = d_x(g h_y) - d_y(g h_x), integrate by parts, use antisymmetry). If two slots hold the same field, the integral equals its own negative. This holds for ANY pair (psi, omega), so psi and omega are drawn independently and are not tied by omega = -lap(psi). Physically: v . grad(psi) = 0, advection does no work; enstrophy is a Casimir (int F(omega) conserved for every F).
- Why it holds exactly on the grid: mode level, <psi J> = sum over p + q + r = 0 of (p x q) psi_hat(p) omega_hat(q) psi_hat(r); the terms cancel in pairs, but only if p + q + r = 0 exactly. The grid cannot tell k from k +- N, so triples with p + q + r = +-N would be wrongly counted as zero-sum. With |m| <= M = (N - 1)//3 the largest sum is 3M < N, so none exist. That is the 2/3 rule, and it only protects band-limited input.

### Test (tests/test_conservation.py::test_jac_conservation)
- N in {24, 30, 32}, 3 psi seeds x 3 omega seeds = 27 runs. Random real fields, band-limited by zeroing the spectrum outside `g.mask_twothirds`; imaginary part of the result asserted at roundoff before `.real`.
- Asserted: |<psi J>| / (rms psi rms J) < 1e-14 and |<omega J>| / (rms omega rms J) < 1e-14 (measured maximum 8.9e-17, below machine epsilon because the mean of N^2 random-sign terms cancels); and rms(J) / (rms|grad psi| rms|grad omega|) > 0.1 as a guard against a Jacobian that returns zeros (so conservation would hold trivially). By Cauchy-Schwarz the ratio lies in [0, 1].
- Measured guard ratio 0.37 to 0.43. For independent isotropic gradients the unmasked value would be 1/sqrt(2) = 0.71; the mask removes the modes of J above M (J has modes up to 2M), which is why it is lower.

### Controls
- Wrong bracket (psi_x omega_y + psi_y omega_x): all 27 runs fail, relative error 1.2e-3 to 9.1e-2 against a 1e-16 threshold.
- Wrong cutoff (M = N//3 for both the input band-limiting and the Jacobian mask, via `dataclasses.replace` on the frozen Grid): fails at N = 24 and N = 30 (relative error 4.4e-3 to 3.0e-2), passes at N = 32, where N//3 = (N - 1)//3 so the two masks are identical. Kept permanently as `test_jac_failure` (N in {24, 30}, asserts the error is above 1e-4).
- Inputs not band-limited (content to N/2): not run separately. The failure mechanism is the same wrapped triples, and the wrong-cutoff control is the harder case (only a sliver of triples, those with all three modes at exactly +-N/3, can wrap), so bulk aliasing fails by more.
- Flipping the sign of J is NOT a control here: -J conserves energy and enstrophy equally.

### Mistakes worth not repeating
- First guard ratio used mean(|grad|^2) without the square root. Symptom: values 0.01 to 0.03 drifting with N (the mean square grows like N^2), which a scale-free ratio cannot do. Corrected value 0.37.
- `.real` inside partial_x, partial_y, laplacian and poisson_inversion makes `test_imaginary` vacuous (the imaginary part of a real array is exactly 0) and hides the Nyquist-zeroing control (O(1) imaginary parts). Reverted; `.real` is taken at the call sites. Class of bug: a projection moved into a primitive hides the signal a test relied on.
- `dataclasses.replace(g, ...)` returns a NEW frozen grid; the first attempt discarded the return value, so the "bad mask" control changed nothing and 27 tests still passed. A test that cannot fail is not a control. Also, control code was left inside `jacobian` in the source and silently overrode the mask for every caller; removed.
- Tight thresholds set 10 to 25 percent above the measurement are fragile; set them one to two orders above the measured maximum instead.
- Committed: (hash)
## 2026-11-10 (mask inside `jacobian`)
Goal: show that `jacobian` zeroes the Fourier array outside the 2/3 band, with a test that fails both when the mask is missing and when it is too narrow.

### Why a dedicated test
The product of two fields band-limited to M has modes out to 2M. With 3M < N the wrapped modes land outside the band, so the in-band modes are exact and the mask discards the rest. Test A (J modes <= 4 < M) and Test B (inputs band-limited, so <psi J> only reads J in band) cannot see a missing mask. If it were missing, the symptom would appear only in long runs, as spectral pile-up near the cutoff and energy drift from aliased energy folding back.

### Test (tests/test_spectral.py::test_jac_mask)
- N in {24, 28, 32} x 3 psi seeds x 3 omega seeds = 27 runs. N = 28 is the tight case (3M = N - 1).
- Region |m| <= M = (N-1)//3 built from `fftfreq` integer mode numbers, independent of `g.mask_twothirds`. Inputs band-limited by zeroing outside the Grid mask.
- Unmasked reference computed inside the test from partial_x, partial_y and fft2, without calling `jacobian`.
- Asserts: (1) max|J_hat| outside the region == 0 exactly. (2) max|unmasked outside| / max|unmasked inside| > 0.1, so that (1) can fail. (3) max|unmasked * mask - J_hat| < 1e-12.

### Measured
- Ratio in (2): 1.06 to 2.05 over the runs visible in the terminal, no trend with N, so the 0.1 threshold has about a 10x margin. Physically: the product's spectrum is a convolution out to 2M, so the content outside the band is as large as the content inside; the mask throws away a lot.
- First version of (2) was an absolute threshold (> 10) in unnormalised fft2 units; measured values were ~600 to ~3000 and grew like N^2. Replaced by the ratio, which is scale-free.

### Controls
- Mask multiplication removed from `jacobian`: (1) fails 27/27, outside magnitude ~600 to ~3000.
- Grid mask narrowed by one mode (M - 1): (3) fails 27/27, magnitude ~270 to ~1900 (N = 24: ~270-380, N = 28: ~790-1060, N = 32: ~1140-1910), while (1) still passes. So (1) guards a missing or too-wide mask, (3) a too-narrow one.
- Both control edits reverted; `git diff src/` clean before the commit.

### Notes / mistakes worth not repeating
- (3) is nearly tautological: both sides come from the same operations, so the difference is exactly 0 and the 1e-12 carries no margin. Its only value is catching in-band truncation, which is why it needed its own control.
- Absolute thresholds on unnormalised FFT quantities drift with N; use ratios.
- Control edits live in the source file while running; revert and check `git diff src/` every time (second time this has needed saying).
- The test is about `jacobian`'s contract, not conservation, so it lives in test_spectral.py.
Committed: (hash)
## 2026-11-13 .. 2026-11-14
Goal: first validation tests for `nse2d.py`: the linear part, then the nonlinear wiring and sign.

### Conventions fixed
- ω = ∂ₓv_y − ∂_yvₓ, ω = −∇²ψ, v = (ψ_y, −ψ_x), J = ψₓω_y − ψ_yωₓ.
- v·∇ω = −J, so ∂ₜω = +J + ν∇²ω and `nonlinear` returns +J.
- State, input and output are vorticity. Zero mean flow assumed (k = 0 mode of v is conserved and removable by a Galilean shift on a periodic box). Not true for a mean B field in MHD, which changes the physics; ⟨B⟩ = 0 must be assumed there.
- Decision: no immutability test. `Grid` stays frozen with read-only arrays (incl. `mask_twothirds`); the test would only catch a forgotten field later.

### Tests added (tests/test_nse.py)
- `test_linear`: N ≡ 0 via monkeypatch of `dmhd.solvers.nse2d.nonlinear`, calls `solve_nse`, compares with ω₀e^{−13ν(2π/l)²T} for ω₀ = sin(2kx)cos(3ky). Parametrised over N, n_steps (1 to 1000) and l ∈ {2π, 3}. Guard: decay > 0.01.
- `test_nonlinear`: ω = cos(3x+y) + cos(2x+y) (wavevectors non-parallel, |k|² = 10 and 5). Hand-derived J = −(1/20)[cos x − cos(5x+2y)], amplitude independent of l. Checks the full Fourier array against the FFT of the hand field, that the four predicted modes (±1,0), (±5,±2) are nonzero, and that everything else is ~0. All relative to max|ĵ_hand|.

### Measured
- Linear control (drop k_y²): error 0.297 predicted, 0.2967 measured (l = 2π, ν = 0.05); 0.358 predicted, 0.3581 measured (l = 3, N = 24). Error identical for 1 to 1000 steps (integrating factor is exact, so no dt dependence).
- Sign-flip control in `nonlinear`: relative error 1.9999999999999993 to 2.0 for every N and l, which is exactly 2|J|.
- Skip Poisson inversion: J(ω, ω) = 0, max = 0.0.
- x/y swapped in `predicted`: |ĵ| at the swapped modes ~1e-15, against a threshold of N²/80.

### Controls
- Dropped k_y² in `L` (in `nse2d.py`, not in the test): fails 24/24.
- −J, skipped Poisson inversion, swapped mode indexing: each fails, all reverted, `git diff src/` checked.
- Mask removed: not a useful control here. All content (|m| ≤ 6) lies inside the mask and below Nyquist, so the output is unchanged. The mask is covered by the `jacobian` test in `test_spectral.py`.

### Notes / mistakes worth not repeating
- The first `test_linear` rebuilt its own L and time loop, so controls on it proved nothing about `nse2d.py`. Always call the function under test; monkeypatch what you need to switch off.
- The `decay` guard caught ν = 0.2 at l = 3 (decay 1e-5): the factor (2π/l)² makes a box with l < 2π much more diffusive.
- Mode prediction for J: self-interactions vanish (ω_a ∝ ψ_a), and cos × cos gives sum and difference modes. I first listed (6,2), (4,2) and missed (1,0).
- A mode pair is (m, n) and (−m, −n). Writing (±5, 2) is wrong.
- Use a bool array as a mask, not a float one.
- Wavenumber for mode m is 2πm/l, not l m/2π. They agree at l = 2π and hide the bug.
- Unnormalised `fft2` coefficients scale as N², so use ratios. Take the scale from the reference, not from the output under test.

Committed: 734f84d
NEXT: (1) Taylor–Green: N(ω₀) at roundoff, then ω₀e^{−2ν(2π/l)²T} for l = 2π and 3, small and large dt. It does not test the N coupling, since N ≈ 0 on that field. (2) dt self-convergence on the `test_nonlinear` field: ratio → 16, fixed n, dt below advective CFL. (3) Energy budget dE/dt = −2νZ with the mask on.
## 2026-12-03 (NSE rollout: order test and stability control)
Goal: verify `solve_nse` + `if_step` end to end at nu = 0 (order 4 in dt on the full 2D nonlinear path), and show what the lambda*dt guard does and does not protect.

### Setup (tests/test_nse.py::test_rollout)
- nu = 0, N = 24, l = 2 pi, omega0 = cos(3x+y) + cos(2x+y) (non-proportional modes, |J| ~ 1/20 |omega|: weakly nonlinear). With L = 0 the integrating factor is 1, so this is plain RK4 on N in 2D (also exercises the `ifftn` fix).
- lambda = k_max * v_max = 7. k_max = (2 pi / l) * ((N-1)//3) (kept modes only), v_max = max|psi_x| + max|psi_y| = 1.0 (a sum of maxima, so an upper estimate). lambda*dt = lambda*T/n_steps; ladder n = 28 * 2^i, lambda*dt = 0.25 .. 0.031. Self-convergence at fixed N: the spatial truncation is identical for every dt and cancels, so no reference solution is needed.
- Why lambda*dt <= 0.3: lambda is the advective rate of the fastest kept mode (|v.k|, imaginary eigenvalue because advection is skew). RK4's imaginary-axis stability limit is 2 sqrt 2 = 2.83, and the error constant grows with (lambda dt)^p, so the dt^4 asymptotics need lambda*dt << 1.

### Measured
- Successive differences (5 step counts): d = 4.095e-11, 2.560e-12, 1.601e-13, 1.021e-14; ratios 15.996, 15.987, 15.679.
- The first two are within 0.1% of 16, so the asymptotic regime is reached already at lambda*dt = 0.25. The third falls 2% short, and the deficit grows as d shrinks (truncation would approach 16 from below instead): floor contamination, ratio ~ 16 d/(d + f). f ~ 0.02 * 1.02e-14 ~ 2e-16, about one ulp of an O(1) field. My earlier estimate of the floor (1e-15 .. 1e-14) was 10-50x too pessimistic; the measurement replaced it.
- Test uses 4 step counts (finest d = 1.6e-13, ~800 f, contamination ~0.1%), ratio tolerance 5%, guard d > 1e-13.
- Break control: dropping the factor 2 on the a2 weight in `if_step` gives ratio 9.23e-5 / 4.61e-5 = 2.0 (order 1), test fails. Reverted; `git status` clean for src/. The sum of weights was 5/6, so the scheme converges to the wrong solution. Self-convergence cannot see that (it passes for any scheme that converges at order 4 to *something*); the Bernoulli `test_order` and the hand-derived `test_nonlinear` pin the exact answer.

### Bugs and mistakes on the way
- `np.max(omega_j - omega_n)` without `np.abs`: signed max of an oscillating error, underestimates the max norm. Same class as `np.max` on complex in the 2026-10-17 entry.
- `2*np.pi/l*(N-1)//3` parses as `(2 pi/l * (N-1)) // 3`, floor-dividing a float product. Agrees at l = 2 pi, wrong elsewhere. Same class as the 2 pi m / l wavenumber bug. Fixed with `((N-1)//3)`.
- Absolute guard thresholds guessed (1e-12, 1e-11) failed; set from the printed ds instead. A fixed absolute guard is only meaningful relative to the measured floor.

### Stability control (tests/test_nse.py::test_rollout_stability)
- Setting n0 = 1 (lambda*dt = 7, 3.5, 1.75, 0.875) still passes. Not a defect of the test: instability grows like |R|^n from a ~1e-16 seed, so it needs ~ln(1e16)/ln|R| steps (|R(7i)| ~ 91 -> ~8 steps; |R(3.5i)| ~ 3.8 -> ~28 steps), and a ladder of 1..8 steps cannot show it. Accuracy is set by the solution's own rate (~0.1), not by lambda. So the lambda*dt <= 0.3 assert is a design guard for the asymptotic regime, not a detector. A stability control needs many steps at fixed lambda*dt.
- First attempt used T = 60*lamdt/lam with n_steps = 80, so the real lambda*dt = 3.5 * 60/80 = 2.625 < 2.83: stable, no blow-up. Class of bug: one quantity (lambda*dt = lambda T / n_steps) defined in two places. Fixed by deriving T from n_steps.
- With T = n_steps*lamdt/lam, lambda*dt = 3.5 for 60 steps stayed bounded (max|omega| = 3.3, solution evolution, not growth). So lambda overestimates the spectral radius of the linearised operator.
- Scan at 60 steps, ratio max|omega_T| / max|omega_0|: lambda*dt = 2, 2.5, 3, 4, 5 -> 1.61, 1.66, 1.70, 1.55, 1.25; 6, 7 -> nan. Fine scan 5.16, 5.162, 5.164, 5.167, 5.168, 5.169 -> 1.70, 1.57, 2.22, 3.4e44, 9.5e207, nan.
- Reading it: the jump of 40+ orders over 0.003 in lambda*dt is not a sharp physical threshold. Once a mode reaches O(1), RK4 iterates the quadratic through its four stages and the amplitude explodes super-exponentially in the last step or two. The onset ~5.165 is where the perturbation reaches O(1) exactly at step 60, so it depends on n_steps. Reaching O(1) from 1e-16 in 60 steps needs |R| ~ 1.85, i.e. z ~ 3.1, not the true limit 2.83. So lambda_eff / lambda ~ 3.1 / 5.165 ~ 0.6 (0.55 if the onset were the true limit). Plausible reason: v varies in space and a wave packet leaves the point where |v_x| + |v_y| peaks, so its rate averages below the local maximum.
- Prediction, not yet measured: at 240 steps the onset should move to ~4.8 (need only |R| ~ 1.17, z ~ 2.9).
- The test as committed uses lambda*dt = 5.168 for the unstable case. That is the knife edge (nan at 5.169), so it may flip with a different BLAS/FFT or platform. Should be ~7 (z_eff ~ 4.2, |R| ~ 7 per step).
- Unstable runs emit overflow/invalid RuntimeWarnings; wrap in `np.errstate(over="ignore", invalid="ignore")`. The assertion is `not (max|omega| <= 10 max|omega0|)`, nan-safe.

Committed: a935cb8 (branch phase1-nse-validation).
NEXT: (1) test_rollout_stability: unstable case lambda*dt = 7 instead of 5.168, errstate around it; re-set the floor guard from the measurement (~2e-14, 100 f) and tighten the ratio tolerance (measured deviation 0.08%, so ~1% leaves >10x margin). (2) Inviscid drift: E = 1/2 <psi omega>, Z = 1/2 <omega^2> at 0 and T for each n; print |dE|/E0, |dZ|/Z0 first, decide assertions after seeing the ratios (16 for the solution error is predicted; for the drift it could be 16 or 32, since odd powers of a skew operator are skew). (3) Taylor-Green decay and the energy budget dE/dt = -2 nu Z with the mask on. (4) Phase 2 gate (Orszag-Tang) is where the schedule is slipping: stop refining test infrastructure here.

## 2026-12-04 .. 2026-12-05 (inviscid drift of E and Z)
Goal: at nu = 0 the Galerkin-truncated nonlinear term conserves E = 1/2 <psi omega> and Z = 1/2 <omega^2> exactly (triads k+p+q = 0 all inside the band). RK4 does not, so the drift must be pure time-stepping error and vanish as dt -> 0. Aliasing breaks the triad cancellation and gives a dt-independent plateau. This is what the test is for: self-convergence cannot see a spatial error, because it cancels in the differences.

### Diagnostics (src/dmhd/diagnostics.py)
- `E(omega, grid)`, `Z(omega)`, `parseval(omega, grid)`. Parseval for unnormalised fft2: mean(psi omega) = (1/N^4) sum_{k != 0} |omega_hat|^2 / k^2.
- Checked by printing only, not yet a test: two-mode field cos(3x+y) + cos(2x+y) gives E = 0.075 (= 1/2 (1/2 * 1/10 + 1/2 * 1/5)), Z = 0.5; Parseval agrees to 2.8e-17 on E = 0.075, imaginary part ~1e-18.
- Drift helper is test scaffolding and lives in tests/helpers.py, not src/ (it imports the solver; diagnostics must not depend on solvers).

### Two-mode field: too weakly nonlinear
- |J| ~ 1/20 |omega|, so the drift reaches the floor after one halving: one clean ratio each (E 14.8, Z 16.4 at 28 -> 56 steps). Not enough to assert an order on.

### Random band-limited field (tests/test_conservation.py::test_drift)
- N = 24, l = 2 pi, T = 1, seed 0. White noise -> 2/3 mask -> omega_hat[0,0] = 0 -> rms 1. Zero mean is physical (circulation around a periodic box vanishes) and needed (Poisson inversion drops k = 0, so a mean makes psi and omega inconsistent and inflates Z0). Normalise after zeroing the mean. Ladder n0 = int(lambda T / 0.25) + 1, n0 * 2^i for 6 levels, lambda*dt <= 0.3 asserted in the helper.
- Signed relative drifts, levels 0..5:
  - dE/E0: -1.617e-9, -2.333e-11, +9.725e-13, +1.369e-13, +1.071e-14, +9.05e-16
  - dZ/Z0: -1.125e-8, -3.712e-10, -1.282e-11, -4.771e-13, -1.976e-14, -9.99e-16
  - ratios E: 69.3, -24.0, 7.1, 12.8, 11.8. Ratios Z: 30.3, 29.0, 26.9, 24.1, 19.8.
- Reading: two-term fit drift = c4 h^4 + c5 h^5 (h = dt / dt_0), fitted on levels 2-3, predicts the other levels to <0.3% (levels 0-1) and residuals ~1e-16 at 4-5.
  - E: c4 = +8.7e-10, c5 = -2.5e-9. Opposite signs, so they cancel near h = 0.35: E changes sign between levels 1 and 2, and the pairwise ratio is meaningless across the crossing.
  - Z: c4 = -6.3e-10, c5 = -1.06e-8. Same sign, so the ratio slides from 32 toward 16 as the h^4 share doubles per halving.
  - Physics: RK4's leading error is mostly phase, i.e. along the level sets of E and Z. Only the normal component changes an invariant, and that enters one order later, so the apparent order at coarse dt is ~5 (|R(iy)|^2 = 1 - y^6/72 in the linear skew case, where the h^4 term is exactly zero). The state-dependent nonlinearity switches on a small h^4 term, which is the true asymptotic order. Interpretation, not tested separately.
  - Floor ~2e-16 relative (from the fit residuals), not 1e-15 as assumed from the two-mode field, and not 1e-13 as I guessed from the E dip.
- My priors were wrong twice ("ratio 16", then "window around 32" and "E dip = floor"). Printing signed drifts settled it: `np.abs` in the helper had hidden the E sign flip.

### Assertions
- Coarsest |dE|/E0, |dZ|/Z0 > 20 floor (not vacuous; nan-safe form).
- Z: on pairs with both levels above 20 floor, |r/24 - 1| < 0.4 (window [14.4, 33.6] covers the principled [16, 32] for same-sign h^4 + h^5). Counter of checked pairs, `assert counter >= 3` (4 on this ladder).
- E and the order bound: |dE_i| <= |dE_0| 16^-i + floor, all relative. Margin shrinks to ~2x at level 5 (asymptotic ratio c4/|c4+c5| ~ 0.54). Do not extend the ladder without a safety factor on the first term, or the floor overtakes the bound.

### Bugs and mistakes on the way
- N, g used before definition in the test (NameError).
- `n0 = (lam*T)//0.25` is a float and rounds down: TypeError in `range`, and lambda*dt can exceed the guard. Now `int(...) + 1`.
- Z-ratio branch `if not (Zs[i] <= f) and (Zs[i-1] <= f)`: missing `not` on the second operand, so the branch never ran and the ratio check was dead code. Caught by reading, not by a test. The counter assertion now guards it.
- Bound mixed units: absolute dE against `floor_relative` made the slack ~9e-14 relative at E0 = 0.046, vacuous at the fine end. Helper now returns signed relative drifts.
- Unrelated fix while here: `test_jac_conservation` took `.real` before asserting on `.imag` (vacuous). Now asserts on the complex array first.

### Controls
- Unmasked IC (mask dropped from the IC only): drift 8.9078e-5 at level 0 and 8.9077e-5 at the failing level. dt-independent plateau, fails the order bound. Shows the test sees a state outside the Galerkin subspace.
- Wrong mask in Grid.make, M = (N-1)//2 (3M >= N, wrapped triads land in the band): test_drift fails on the Z ratio, |r/24 - 1| = 0.958, i.e. r ~ 1.0 (plateau). 27 other tests fail too (all test_jac_conservation cases). Reverted, src/ clean.


Committed: 72f3b73 (branch phase1-nse-validation).
NEXT: (1) Formal diagnostics test: E = 0.075 and Z = 0.5 on the two-mode field, Parseval agreement. Needed before the energy budget: every drift check is relative, so it is blind to a wrong factor or sign in E, and dE/dt = -2 nu Z needs the absolute normalisation. (2) Carry over from 2026-12-03: test_rollout_stability at lambda*dt = 7 with errstate; re-set floor guard and ratio tolerance in test_rollout. (3) Taylor-Green decay and the energy budget dE/dt = -2 nu Z. (4) Phase 2 gate (Orszag-Tang): drift work took two sessions, stop refining test infrastructure.

## 2026-12-06 (E, Z, Parseval tests; viscous energy budget)
Goal: pin the absolute normalisation of E and Z (every drift check divides by E0, Z0 and is blind to a wrong factor), then test the nu > 0 path through the integrating factor on the full nonlinear problem: dE/dt = -2 nu Z. Physics: dE/dt = <psi omega_t> = <psi J> + nu <psi lap omega>; the first term vanishes on the truncated grid (previous entry), the second is -nu <omega^2> after two integrations by parts. Exact for the Galerkin system, so any residual is time stepping or quadrature.

### Diagnostics tests (tests/test_diagnostics.py)
- `test_metrics(l)` for l = 2 pi and 3: omega = cos(2 pi (3x+y)/l) + cos(2 pi (2x+y)/l). Reference Z = 0.5 (independent of l), E = 0.075 (l / 2 pi)^2 (every k scales by 2 pi / l). Absolute tolerance 1e-14. The l = 3 case is the one that catches the 2 pi m / l wavenumber bug class; it is invisible at l = 2 pi. Reference written from the physics, not copied from output.
- `test_pos_par`: random band-limited zero-mean field. E > 0 (psi_hat = omega_hat / |k|^2, so <psi omega> = sum |omega_hat|^2 / k^2 > 0), and Parseval: mean(psi omega) agrees with N^-4 sum |omega_hat|^2 / |k|^2 to 1e-14 relative (abs of the complex difference, so the imaginary part is covered too).
- Bug found by reading: `parseval` set the k = 0 entry of |k|^2 to 1, so the spectral side included |omega_hat_0|^2 / N^4 while the real-space side (psi_hat_0 = 0) did not. The two agree only for zero-mean input. Fixed by projecting onto the Galerkin subspace inside the function (mask, omega_hat[0,0] = 0), documented in the docstring: inputs outside the band or with a mean are not detected by it.
- Controls: sign of poisson_inversion flipped: all three tests fail (test_metrics at both l, test_pos_par on the positivity assert, so the Parseval line was not reached). Drop the 1/2 in E: test_metrics fails (E = 0.15 vs 0.075), test_pos_par still passes. So the absolute and the cross-check tests are independent. Not run: a control that fails the Parseval line on its own (kx**2 instead of kx**2+ky**2 in parseval).

### Budget (tests/test_conservation.py::test_budget)
- Setup: N = 24, l = 2 pi, nu = 1e-3, T = 1, same random band-limited zero-mean field as test_drift but NOT normalised to rms 1 (seed 0). Chunked run omega_{j+1} = solve_nse(omega_j, nu, Delta, m, l), Delta = T/J, m steps per chunk; E_j, Z_j recorded; Simpson (`scipy.integrate.simpson`, dx = Delta, J even). R = E(T) - E(0) + 2 nu int Z dt.
- dt must be defined once: dt = T/n, Delta = m dt, m = n // J. First attempt (m0 = ceil(n0/J) with a stale J = 8, m0 = 3) could not be halved to double J (m = 1 forever). Fix: choose dt from the finest J, then J in {J_max, J_max/2, ...} with m = n/J. Also `int(n0/J) + 1` is one step too many when J divides n0; `math.ceil`.
- Measured R/|dE|, decomposed as R = e(dt) + q(J) (time stepping + quadrature):
  - J = 8, m = 3, 6, 12, 24 (n = 24..192): -5.29e-9, 2.187e-9, 2.210e-9, 2.199e-9. Plateau independent of dt: the Simpson error at Delta = 1/8. Only the first point sees RK4.
  - n = 96, J = 8, 16, 32: 2.2105e-9, 1.501e-10, 2.168e-11. Ratios 14.7 (Simpson, ~16), then 6.9: leftover RK4 error at dt = T/96 (~1e-11), not roundoff (~1e-14 relative on a 1e-3 dissipation).
  - n = 32, J = 32, 16, 8: -1.2018e-9, -1.0734e-9, +9.87e-10. Model check: e(T/32) = -1.21e-9, q(16) = 1.4e-10, q(8) = 2.21e-9 predicts -1.07e-9 and +1.0e-9: matches to the printed digits. The sign flip is the two terms crossing, so a pairwise ratio across it means nothing (same situation as the E drift).
  - Order of e not claimed: -1.2e-9 at T/32 vs ~+1.3e-11 at T/96 has the right magnitude for dt^4 (x81) but the opposite sign, so there is a competing term.
- Operating point n = 64 (dt = T/64), J = 16, m = 4: R/|dE| = 1.70e-10, |dE|/E0 = 2.10%. Assertions: lambda dt < 0.3 (lambda from `lam` in tests/helpers.py), dE < 0 (signed), |R|/|dE| < 1e-9 (~6x margin), 0.01 < |dE|/E0 < 0.05 (two-sided, so a solver that ignores nu cannot pass vacuously).
- Controls (all fail):
  - nu = 0 passed to solve_nse only (integral keeps nu): dE = +1.97e-14 (RK4 drift), fails `dE < 0`; would also fail |R|/|dE| (~1e10) regardless of the sign.
  - 2 nu passed to solve_nse: R/|dE| = 0.4999999999. Exactly 1/2 by algebra (dE = -4 nu int Z, integral +2 nu int Z), and the 1e-10 deviation is the measured residual: the budget closes quantitatively.
  - |k| instead of |k|^2 in L (edit in nse2d.py, reverted, `git diff src/dmhd/solvers/nse2d.py` empty): R/|dE| = 3.16. This one tests solve_nse's construction of the viscous operator, not the test inputs.
- The test is nearly blind to the RK4 order (quadrature dominates); the rollout order test covers that. Its job is the nu > 0 path through the integrating factor.

### Open
- `lam` in tests/helpers.py duplicates the lambda block in `drift_helper` and in test_nse.py; switch them over.
- The ratio and the floor guard in test_rollout, and test_rollout_stability at lambda dt = 7 with errstate (carried over from 2026-12-03).
NEXT: (1) Taylor-Green decay (exact e^{-2 nu k^2 t}, tests the integrating factor alone, J = 0). (2) Open items above. (3) Phase 2 gate (Orszag-Tang): test infrastructure has taken three sessions, stop refining it.

Committed: 372eef6 (branch phase1-nse-validation).

## 2026-12-07 (Taylor-Green: integrating factor alone)
Goal: test the viscous operator and the integrating factor with J = 0, where the exact solution is known. For any omega supported on one shell |k|^2 = const, psi = omega / |k|^2, so J(psi, omega) = 0 and omega(t) = omega_0 e^{-nu kappa^2 t}, kappa^2 = |m|^2 (2 pi / l)^2. (E and Z decay as e^{-2 nu kappa^2 t}; omega itself as e^{-nu kappa^2 t}.) With N = 0 the integrating-factor step is exact for any n_steps, so the test also pins stiff stability: explicit RK4 amplifies by R(-3) = 1.375 where the truth is 0.050.

### Tests (tests/test_nse.py)
- `test_tg(l, a, n_steps)`, l in {2 pi, 3}, a in {1, 3, 10}, n_steps in {1, 4, 16}. Two fields: omega_0 = 2 sin(kx) sin(ky) (kappa^2 = 2 (2 pi / l)^2) and a random field on the shell |k|^2 = 25 (12 modes, rms 1, seed 0; its Laplacian eigenvalue is asserted to 1e-13 first, so the field is on the shell). nu = a l^2 / 8 pi^2 gives nu kappa^2 T = a for the single mode, nu / 12.5 gives the same exponent for the shell. Absolute error < 1e-14.
- `test_tg_limnu(l, n_steps, X)`, X = nu kappa^2 T in {1e-2, 1e-3, 1e-4, 1e-5, 0}. dev = max|omega - omega_0| = X max|omega_0| (1 - X/2 + ...); assert |dev / (X max|omega_0|) - 1| < X. X = 0: dev < 1e-14 (nothing may change at nu = 0). Parametrised by X, not nu, so the tolerance is the truncation of the expansion.
- Why a <= 10: scanning nu upward, the absolute error flattens once the exact solution drops to the roundoff floor (~6e-18 on the shell field). Absolute error is meaningless there; tests live where e^{-a} >> floor. Hypothesis, not checked: the floor is the roundoff residual of J on the shell.
- Measured worst case over all test_tg cases: 2.3e-15 (typical 1e-16 to 1e-15). The 1e-14 tolerance is only ~4x above it, below the 20x I want. Seed and N are fixed so it is deterministic here; loosen to ~5e-14 if it flakes on another platform (a = 10 spurious dissipation of 1e-8 still gives 9e-13).

### Controls (all edits to nse2d.py, reverted each time)
- |k| for |k|^2 in L: 66 fail (of 74 at the time).
- Factor 2 in L: 66 fail; limnu quantity ~0.99998 (rate doubled).
- Wavenumbers in L divided by 2 pi / l (integer wavenumbers): 33 fail, 41 pass. Every failing id is l = 3 (test_linear, test_tg, test_tg_limnu); all l = 2 pi pass. This is why l = 3 is parametrised.
- Viscous term explicit (L = 0 in if_step, L u_hat added to N): n_steps = 1 errors 0.0142, 2.65, 582 for a = 1, 3, 10 = 2 |R(-a) - e^{-a}| with R the RK4 stability polynomial, as predicted. n_steps >= 4 blow up (1e2 ... 1e206, nan): not the TG mode (z = a / n) but the highest grid modes, z = nu k_max^2 h = O(100) a / n_steps >> 2.78; roundoff there is amplified and then the nonlinear term feeds it. I had predicted ~1e-7 at n = 16 from the TG mode alone: wrong, the stiffness is a property of the grid, not of the solution.
- Output times (1 - 1e-8): test_tg errors 7.36e-9, 9.96e-10, 9.08e-13 = 2 e^{-a} 1e-8; limnu fails at X = 1e-5 (9.95e-4 vs tolerance 1e-5, = 1e-8 / X). test_tg catches it first, so limnu is not the sole detector of nu-independent dissipation; its extra value is the X = 0 case and the rate scaling.
- Blindness check: sign of the nonlinear term flipped. All TG tests pass (J = 0, as designed); only test_nonlinear fails in test_nse.py (6 cases, quantity 2.0 = |-j - j| / |j|). The conservation tests are sign-blind too (-J conserves E and Z), so test_nonlinear alone guards the sign.

### Open
- Run the full suite with the sign of J flipped and record what else fails; if nothing, add a test that sees the sign (Orszag-Tang will be the first thing to exercise it).
- `lam` dedupe; test_rollout floor guard and ratio tolerance; test_rollout_stability at lambda dt = 7 with errstate (carried over).
- Parseval-line-only control (kx**2 instead of kx**2 + ky**2).
NEXT: Phase 2 gate (Orszag-Tang). Test infrastructure has now taken four sessions for the NSE alone; the next session starts MHD.

## 2026-12-12 (Parseval controls, lam dedupe, rollout thresholds)
Goal: close the open items from 12-06 and 12-07: controls on the Parseval line, one `lam`, and the carried-over `test_rollout` / `test_rollout_stability` edits. Full suite: 216 passed.

### Parseval (tests/test_diagnostics.py::test_pos_par, src/dmhd/diagnostics.py::parseval)
- Controls on the Parseval line (the positivity line was covered on 12-06):
  - `kx**2` for `kx**2 + ky**2`: relative error inf (divide by zero: kx = 0 on a whole line of modes). Fails, but through a warning, not a finite mismatch.
  - N^-4 -> N^-2: 575.0000000000001 = N^2 - 1 for N = 24.
- The mean projection (`omega_hat[0,0] = 0`) had no test that could see it. The test zero-meaned its own input, so deleting the projection left it green; the bug had been found by reading and no test had ever failed on it. Class: the test input already satisfies the precondition the code under test enforces. Fix: after zeroing, add c = 1 to the field, so the input has an exact mean. Control (projection deleted from parseval): spectral side 0.5430833645527519 against 0.04308336455275191, difference 0.500000 = c^2/2, relative error 11.605. Not c^2: kx[0][0] = ky[0][0] = 1 makes |k|^2 = 2 at k = 0, so the stray term is |omega_hat_0|^2 / (2 N^4) = c^2/2. My prediction (c^2, relative ~26) was off by exactly that factor; the printed numbers settled it. The docstring said "set to 1"; it now says 2.
- The 2/3 mask inside parseval was redundant. Parseval is orthogonality of Fourier modes and holds for any field on the grid as long as both sides use the same |k|^2; the mask only changed which field both sides saw. Control: deleted it and fed a full-spectrum zero-mean random field (no band limit): still agrees to 1e-14. Removed from parseval, and from the test input, which now covers every mode including Nyquist (a coverage gain, not only cleanup). In the mean control the difference is exactly 0.500000, so the mask removal contributes nothing.
- Docstring rewritten: mean projection only, |k|^2 = 2 at k = 0, no band limit needed.

### lam (tests/helpers.py)
- `lam(omega, l)`: dropped the unused `T` and the dead `nu = 0`. `test_rollout`, `test_rollout_stability` and `test_budget` use it; the local is called `la` (a local named `lam` shadows the function: `lam = lam(...)` is an UnboundLocalError).
- `drift_helper` now calls `lam` too (local renamed `la`; same shadowing reason). Not done, optional: pin lam by hand. On the two-mode field lambda = 7 at every l (k_max = 7 (2 pi / l), v_max = (l / 2 pi) * 1; the l-dependence cancels); would catch the `(N-1)//3` precedence bug at l = 3.

### test_rollout / test_rollout_stability (thresholds from 12-03)
- test_rollout: ratio tolerance 5% -> 1% (measured deviations 0.03% and 0.08%); floor guard 1e-13 -> 2e-14 (100 f, f ~ 2e-16; the finest d = 1.6e-13 had only 1.6x margin over the old guard, 8x over the new one). Claudio reports the guard-trip control (a fifth ladder level, d ~ 1.0e-14 < 2e-14, must trip) was run and failed as expected; the values were not recorded.
- test_rollout_stability: unstable case lambda dt = 5.168 (knife edge, nan at 5.169) -> 7. The suite gives 3 RuntimeWarnings (invalid value in fft) from the nan at lambda dt = 7; `np.errstate(over="ignore", invalid="ignore")` around that run is not yet added.

### Open
- errstate around the lambda dt = 7 run (warnings only, no failures).
- Optional pinned lam test.
- `test_tg` abs 1e-14 is ~4x above the measured worst case 2.3e-15 (12-07); accepted by Claudio, deterministic here (fixed seed and N).
NEXT: Phase 2 (Orszag-Tang). The NSE validation is done; stop refining test infrastructure.

### Sign of J (full suite, sign flipped in `jacobian`)
- 34 failed, 182 passed: 6 `test_nonlinear` (quantity 2.0 = |-j - j|/|j|), `test_jacobian` (12.0 = 2 max|J|) and 27 `test_jac_mask`. Everything else passes: Taylor-Green, drift, budget and rollout are blind to the sign of J, as designed (-J conserves E and Z, J = 0 on a shell). So the sign is guarded at two levels (the `jacobian` unit tests and the `nonlinear` wrapper test), not by a single test as I feared on 12-07 (that flip was in `nonlinear` and only `test_nse.py` was run). Source reverted, `git diff src/` clean.

## 2026-12-13 .. 2026-12-29 (Phase 2 start: merge, rename, MHD equations, stacked state in if_step)
Goal: start Phase 2. Merge Phase 1, free the name psi for the flux function, derive the 2D resistive MHD system in the repo's conventions, and make `if_step` safe for a stacked (omega, psi) state before `mhd2d.py` uses it.

### Housekeeping
- `phase1-nse-validation` merged into `main` as 3293617 (no-ff; `main` first fast-forwarded to the README commit 2f8ad08 made on GitHub). Branch `phase2-mhd` created from it.
- Streamfunction renamed psi -> phi in src and tests: 52 lines in 6 files, checked rename-only. Untouched: earlier LOGBOOK entries (a dated record), `epsilon` in make_figures.py, base64 image data in the notebook. psi now means the magnetic flux function. Committed: a0799b6.

### Equations (derived on paper, 12-16 .. 12-24)
- Start: incompressible resistive MHD with rho = 1 and B in Alfven units (j = curl B): d_t v + (v.grad)v = -grad p + j x B + nu lap v; d_t B = curl(v x B) + eta lap B; div v = div B = 0.
- Conventions: v = (phi_y, -phi_x), omega = -lap phi; B = grad psi x e_z = (psi_y, -psi_x) = curl(psi e_z), j = -lap psi; J(f, g) = f_x g_y - f_y g_x. For any scalar f: v.grad f = -J(phi, f) and B.grad f = -J(psi, f).
- Result:
    d_t omega = J(phi, omega) - J(psi, j) + nu lap omega
    d_t psi   = J(phi, psi) + eta lap psi
- Vorticity step: curl(j x B) = (B.grad) j - (j.grad) B (div B = div j = 0), and (j.grad) B = j_z d_z B = 0 in 2D, the magnetic analogue of vortex stretching vanishing.
- Induction step, uncurled: with G = (d_t psi - (v x B)_z - eta lap psi) e_z, curl G = (g_y, -g_x, 0) = 0 forces g = g(t), a spatial constant. It only shifts the mean of psi, which B does not see; gauge g = 0, consistent with zero-mean psi. Swapping curl, lap and d_t is allowed: constant-coefficient linear operators commute (Fourier multipliers on the periodic box).
- Mistake: the first pass wrote v = (-phi_y, phi_x) in the cross product and got d_t psi = J(psi, phi), the wrong sign. The checks B = 0 (recovers NSE) and j = f(psi) (Lorentz term vanishes) cannot see it: they test each equation alone, not the relative sign between them.
- Energy-exchange check (the one that pins the relative sign): E_K = 1/2 <phi omega>, E_M = 1/2 <psi j> (integration by parts), d_t E_K = <phi d_t omega>, d_t E_M = <j d_t psi> (self-adjointness of -lap). With the cyclic identity (2026-11-09): advection does no work (<phi J(phi, omega)> = 0), the Lorentz term gives -<j J(phi, psi)> to the flow, induction gives +<j J(phi, psi)> to the field. They cancel: energy is exchanged, not created.
- Budgets (nonlinear parts vanish by the cyclic identity):
    dE/dt               = -nu <omega^2> - eta <j^2>          (derived)
    d/dt 1/2 <psi^2>    = -eta <|B|^2>                       (given in chat, not yet rederived by hand)
    d/dt <omega psi>    = -(nu + eta) <omega j>              (cross-helicity <v.B> = <omega psi>; given in chat, not yet rederived)
  Enstrophy is no longer conserved: the Lorentz term is a source of vorticity. Do not carry the NSE Z-drift test over to MHD.

### Stacked state in if_step (src/dmhd/timestep.py, tests/test_timestep.py::test_recordingN)
- Problem (open since 2026-11-08): `ifftn` transforms all axes. On a (2, N, N) state the length-2 inverse DFT along the field axis hands N ((a0 + a1)/2, (a0 - a1)/2) instead of (a0, a1): right shape, plausible fields, no exception.
- Options considered: (A) an `axes` argument; (B) pass the inverse transform in; (C) N maps Fourier -> Fourier and the stepper never transforms; (D) tuple state. Chose A: smallest change before Orszag-Tang, and the JAX port rewrites the stepper anyway. Default `axes=None` keeps Burgers and NSE unchanged. Weakness accepted: a caller that forgets `axes` gets the silent bug back; only this test guards it.
- Test: z_hat = stack(fft2 u, fft2 v), u and v from independent seeds; stacked L = (-nu k^2, -eta k^2) with nu = 1, eta = 3, so a wrong per-field damping is visible; spy N returns complex zeros shaped like the STATE (an (N, N) return would broadcast into the (2, N, N) arithmetic and hide shape bugs); the reference uses `ifft2` (last two axes only), so it cannot share the stepper's transform; every assert compares the whole (2, N, N) array, so both fields are checked. dt = 1e-5, tolerance 1e-12.
- Bug in the first version of the test: the state was built with fftn(np.array([u, v])), which transforms the field axis while building the INPUT. Same class as the bug under test.
- Controls:
  - `axes` omitted (all-axes ifftn): fails at stage 1 with 5.318762069136023. Predicted ~2 from field 0 ((v - u)/2, sigma 0.71): wrong. Field 1 dominates: it receives (u - v)/2 instead of v, error (u - 3v)/2, sigma sqrt(10)/2 = 1.58, max over 576 points ~3.3 sigma ~5.2. When an assert takes the max over several fields, predict per field.
  - `Li[::-1]` passed to `if_step` only (reference E still built from Li): fails with 0.003903883557668575. Stage 1 has no E and passes. Predicted (eta - nu)(dt/2) max|lap u| ~ 2 * 5e-6 * 375 ~ 3.8e-3 (white noise at N = 24: rms |k|^2 ~ 114, max ~3.3x that). Swapping Lu and Lv where they are DEFINED would change the reference too and pass vacuously.
- Both reverted. Full suite: 216 passed, 3 warnings (the known nan at lambda dt = 7 in test_rollout_stability).

### Open
- `if_step` docstring does not mention `axes` yet.
- `jacobian(phi, omega, grid)` is the general bracket; MHD calls it as J(phi, psi) and J(psi, j), so the argument names mislead. Generic names (a, b) pending.
- Rederive the psi^2 and cross-helicity budgets by hand.
- errstate around the lambda dt = 7 run (carried).
NEXT: session 2, `mhd2d.nonlinear` at an instant, no time stepping. (1) Reduction: psi = 0 gives exactly `nse2d.nonlinear`. (2) Hand-derived pair with j not proportional to psi (two modes of different |k|). (3) Instantaneous conservation of E, <psi^2> and <omega psi> for independent random band-limited (omega, psi), to roundoff. Control: flip only the Lorentz term; E and H_c must fail, <psi^2> must still pass.

## 2026-12-29 .. 2026-12-30 (mhd2d.nonlinear at an instant)
Goal: session 2 of Phase 2. `mhd2d.nonlinear` verified at a single instant, no time stepping: reduction to NSE, a hand-derived pair, and instantaneous conservation of the three ideal invariants, each with controls that show which sign pairing it sees.

### Interface (src/dmhd/solvers/mhd2d.py)
- `nonlinear(state, grid)`: state = stacked PHYSICAL (omega, psi), shape (2, N, N). phi = poisson_inversion(omega), j = -laplacian(psi). Returns the stacked masked Fourier array (J(phi, omega) - J(psi, j), J(phi, psi)). Built directly from `jacobian`, `poisson_inversion`, `laplacian`, NOT from `nse2d.nonlinear`, so the reduction test compares two independent paths.
- `l` dropped from `nse2d.nonlinear` (it was never used) and from every call: the stepper lambda in `solve_nse`, the monkeypatched stub in `test_linear`, `test_nonlinear` in test_nse.py.
- Physical asymmetry: phi is two derivatives smoother than omega (1/k^2), j two derivatives rougher than psi (k^2). J(psi, j) is the roughest term in the system (effectively three derivatives of psi): where dealiasing matters most and where current sheets show first.

### test_reduction (tests/test_mhd.py)
- psi = 0, random omega, N = 10: row 0 equals `nse2d.nonlinear(omega)` to 1e-12, row 1 == 0 exactly (pins the row order).
- Control: psi random (seed 1): 725.5073962906642 (unnormalised fft2 units).

### test_nonlinear: hand-derived pair (N in {20, 24, 28}, l in {2 pi, 3})
- psi = cos A + cos B, A = 3x + y (|k|^2 = 10), B = 2x + y (|k|^2 = 5); omega = cos(x + y) (|k|^2 = 2); all in units of 2 pi / l. Two modes of DIFFERENT |k| on purpose: a single mode has j proportional to psi and the Lorentz term vanishes identically.
- J(psi, lap psi) = 5 sin A sin B = 5/2 (cos x - cos(5x + 2y)). General form for two modes: (|k_A|^2 - |k_B|^2)(k_A x k_B) sin A sin B; here (10 - 5)(3*1 - 1*2) = 5. The Lorentz force vanishes for equal |k| (j proportional to psi on a shell: force-free) and for parallel wavevectors.
- Vorticity row: -J(psi, j) = +J(psi, lap psi), scaled by (2 pi / l)^4 (j adds two derivatives, J two more). J(phi, omega) = 0 (single-mode omega).
- Induction row: phi = +1/2 cos(x + y), J(phi, psi) = -1/2 (cos 2x - cos(4x + 2y)) - 1/4 (cos x - cos(3x + 2y)). Scale-free in l: the 1/k^2 in phi cancels J's two derivatives.
- Mistakes on the way:
  - j written as lap psi instead of -lap psi, in the derivation AND in mhd2d.py. Code and reference carried the same wrong sign, so at l = 2 pi they agreed and the test would have passed with the Lorentz force pointing the wrong way. Class: a shared error in reference and code cancels in the comparison.
  - phi = -1/2 cos(x + y) (Poisson sign, the same slip in the other direction).
  - Reference amplitudes without (2 pi / l)^4: first failure 18.241301932642468 at l = 3 = (2 pi / 3)^4 - 1 = 19.24 - 1 exactly.
- Controls:
  - Lorentz sign flipped: 2.0 at every (N, l). I predicted 38.5 at l = 3: wrong, the normaliser max_j is the Lorentz row at both l (980 vs 196 at N = 28, l = 2 pi), so it scales by the same (2 pi / l)^4 and the ratio is exactly 2.
  - Induction sign flipped: 0.4 at l = 2 pi (2 * 196 / 980), 0.02078861406573579 at l = 3 (= 0.4 / 19.24). Row 1 does not scale with l, so this is the control where the two box sizes must differ.
  - Advection sign flipped: passes (J(phi, omega) = 0 for this pair; test_reduction catches it).

### test_nl_conservation (N in {24, 30, 32}, psi seeds 0-2, omega seeds 3-5: 27 runs)
- Independent random (omega, psi), band-limited by the grid mask (exact cancellation needs 3M < N), imaginary parts checked. Output transformed back with ifftn over the spatial axes; imaginary part asserted RELATIVE to max|real| < 1e-14.
- Asserted to 1e-14, each normalised by rms products of the fields involved:
  - energy      <phi * row0> + <j * row1> = 0   (weights = functional derivatives of E)
  - <psi^2>      <psi * row1> = 0
  - cross-hel.   <psi * row0> + <omega * row1> = 0
  Measured maxima (from 1e-18 probes): E ~7e-17, <psi^2> ~6.7e-17, cross-helicity 1.33e-16. Margin 75-150x; same floor as Phase 1 (8.9e-17).
- Guards against a trivial pass:
  - row 1: rms(row1) / (rms|grad psi| rms|grad phi|) = 0.53-0.60, threshold 0.1.
  - row 0: rms(row0) / (rms|grad omega| rms|grad phi| + rms|grad j| rms|grad psi|) = 0.118-0.142, threshold 0.03 (~4x below the minimum, as for the Phase 1 Jacobian guard). The ratio is low for a physical reason: j and psi are the same field, single-shell components are force-free, only cross-shell pairs contribute.
  - Guard control: rms_row0 x 0.1 -> 0.012-0.016, fails (run at threshold 0.1; below 0.03 by the same numbers).
- Mistakes on the way:
  - Products of PHYSICAL fields with the FOURIER output of `nonlinear` (its if_step contract): values ~1e-4 with no N trend. Class: an array in the wrong space (as with the mask on 11-08).
  - rms_row1 computed from nl[0] (copy-paste).
  - Imaginary-part check absolute at 1e-13 failed at 2-4e-13: |nl| ~ 1e3-1e4, so roundoff is ~1e-16 relative. Absolute thresholds on unnormalised quantities drift; use ratios (third time in this logbook).
  - Row-0 guard written as rms_row0 / (a) + b > 0.1: precedence made it (rms_row0 / a) + b with b ~ 800-4000, so it could never fail. Class: vacuous assertion. Found only by printing the guard's value.
  - `10e-1` is 1.0, not 0.1 (a control that changed nothing).
- Controls (each flip in mhd2d.py, reverted; individual asserts removed to see what the others catch):

  | flip in             | energy           | <psi^2> | cross-hel.     | test_nonlinear       | test_reduction |
  |---------------------|------------------|---------|----------------|----------------------|----------------|
  | Lorentz  -J(psi, j) | fails 1e-3..2e-2 | passes  | passes         | 2.0                  | passes         |
  | induction J(phi,psi)| fails 1e-3..2e-2 | passes  | fails 5e-6..7e-4 | 0.4 / 0.0208       | passes         |
  | advection J(phi,om) | passes           | passes  | fails 5e-6..7e-4 | passes             | 25.37          |

  Energy pins Lorentz vs induction (the motor/dynamo exchange); cross-helicity pins advection vs induction; <psi^2> sees no sign (every term vanishes alone) and guards structure (e.g. omega in place of psi in row 1). A global sign of J passes all three; test_nonlinear guards it.
  I first predicted that a Lorentz flip breaks cross-helicity too: wrong, <psi * J(psi, j)> = 0 whatever the sign.
  Lorentz and induction flips break energy by the same amount (both leave 2 <j J(phi, psi)>): 8.8256e-4 vs 8.8265e-4 at [4-0-24], different only through rms_row0 in the normaliser.
- Full suite: 250 passed, 3 warnings (the known nan at lambda dt = 7).

### Open
- mhd2d.nonlinear docstring is still a copy of the NSE one (says J(phi, omega)).
- Reference arrays in test_nonlinear: `j_hat_hand_1` is row 0 and `j_hat_hand_0` is row 1; rename.
- Unused imports in tests/test_mhd.py.
- Carried: `axes` in the if_step docstring; `jacobian` argument names; rederive the psi^2 and cross-helicity budgets by hand; errstate around lambda dt = 7.
NEXT: session 3, `solve_mhd`. (1) Linear test with nu != eta (N switched off). (2) End-to-end reduction: psi_0 = 0 must reproduce `solve_nse` to roundoff; this is the test that catches a forgotten `axes=(-2, -1)` (N would receive (omega/2, omega/2) and psi would appear from nothing). (3) Ideal drift of E, <psi^2>, <omega psi> scaling with the stepper's order. (4) Budgets dE/dt = -nu <omega^2> - eta <j^2> and the other two. Then Orszag-Tang.

## 2026-12-30 (solve_mhd: linear, psi = 0 and phi = psi tests)
Goal: session 3 of Phase 2, first half. Put `mhd2d.nonlinear` in the time loop and check it wherever the answer is known in advance.

### Budgets (paper)
- <psi^2> and <omega psi> budgets rederived by hand; both agree with the 12-13 entry.
- Mistakes on the way: +psi J(phi, omega) carried into the main line where the side calculation gave a minus (the brackets would add instead of cancel), and lap psi = +j (the same j sign as in session 2). The limit phi = psi, nu = eta catches the second: <omega psi> = E there, so both budgets must coincide.

### solve_mhd (src/dmhd/solvers/mhd2d.py)
- State in and out: stacked PHYSICAL (omega, psi), shape (2, N, N). L = (-nu k^2, -eta k^2); `if_step` called with axes=(-2, -1).

### test_linear (N in {20, 24, 28}, n_steps 1 to 1000, l in {2 pi, 3}: 24 runs)
- N switched off with a stub returning (2, N, N); omega and psi on different modes (|m|^2 = 13 and 10), nu = 0.05, eta = 0.03.
- Control, nu and eta swapped in L: 24/24 fail, 0.156666 at l = 3 for every n_steps. Predicted 0.15667 from psi (omega gives 0.123).
- Blind to everything that enters through N, including `axes`.

### test_psizero (N in {20, 24, 28})
- psi_0 = 0 reproduces `solve_nse`, and psi stays exactly 0. Guard: the nonlinear term changes omega by 0.26-0.37 relative to pure diffusion (threshold 0.1).
- Control, `axes` omitted: 3/3 fail with nan. Claude predicted a finite O(1) error: wrong. N receives psi = omega/2, a large rough field, and the Lorentz term takes three derivatives of it, so the corrupted equations are far stiffer than the dt from `lam` (which only sees v) allows.
- nan alone does not identify the bug. Scratch runs at N = 20: with 16000 steps the run is finite and max|psi| ~ 60 instead of 0; with omega_0 x 0.1 the omega error is ~6.8 relative at 200 and at 2000 steps, so it comes from the equations and not from dt.

### test_psieqphi (N = 24, nu = eta = 0.05)
- phi_0 = psi_0, random band-limited field: J(phi, omega) = J(psi, j) and J(phi, psi) = 0, so every mode decays as e^{-nu k^2 t}. The MHD analogue of Taylor-Green, but broadband. Physically, magnetic tension balances inertia.
- dt from 2 lam, since signals travel at v +- B and here B = v. Relative error 5.1e-15 (omega), 3.9e-15 (psi), tolerance 1e-13. Guard: max|J(phi_0, omega_0)| = 1.8, threshold 0.5 (N = 0 would pass the test otherwise).
- Controls: Lorentz sign flipped, omega error 0.458; eta = 0.03 in the solver, omega error 0.0439.
- Lorentz flip on the whole of test_mhd.py: 34 failed (27 conservation, 6 hand-derived, this one). test_reduction and test_psizero pass, as they must with psi = 0.
- Mistake on the way: decay built from the 1D `waveseven`, which broadcast to e^{-nu ky^2 T} and dropped kx^2 (error 31.12). Class: shape mismatch hidden by broadcasting. The solver was right, the reference was wrong.

Full suite: 278 passed, 3 warnings (the known nan at lambda dt = 7).

### Open
- Docstrings: `solve_mhd` and `mhd2d.nonlinear` are still NSE copies (no psi equation, no eta; <B> = 0 is an assumption, a mean field cannot be removed by a Galilean shift).
- test_psizero asserts agreement below 1e-15 (measured 0.0): tight, a reordering of operations could trip it.
- Carried: swapped `j_hat_hand_0`/`_1` names; unused imports in test_mhd.py; `axes` in the if_step docstring; `jacobian` argument names; errstate around lambda dt = 7.
NEXT: ideal drift (nu = eta = 0) of E, 1/2 <psi^2> and <omega psi>. Extend `lam` to v +- B first (psi = 0 gives the old value, phi = psi twice it). Independent random omega and j, each rms 1, psi = poisson_inversion(j). Normalise the <omega psi> drift by E_0. Print the ratios before setting thresholds. Then the budgets, then Orszag-Tang.

## 2026-12-30 .. 2026-12-31 (MHD ideal drift and dissipation budgets)
Goal: session 3 of Phase 2, second half. Runs where every term is active and no exact solution exists: check what `solve_mhd` conserves at nu = eta = 0, and that dissipation removes exactly what the budgets say.

### Added
- diagnostics.py: `Ch` = <omega psi> = <v.B> (cross-helicity), `mspot` = 1/2 <psi^2>. Magnetic energy is `E(j, grid)`, since 1/2 <psi j> has the same form as 1/2 <phi omega>.
- helpers.py: `lamex(state, l)` = k_max max(|v_x| + |v_y| + |B_x| + |B_y|), because signals travel at v +- B. Reduces to `lam` for psi = 0 and to 2 lam for phi = psi. Upper bound, at most a factor 2 above the exact maximum over the two signs.
- helpers.py: `drift_helper_mhd`.

### test_driftmhd (N = 24, l = 2 pi, T = 1, nu = eta = 0)
- Independent random band-limited omega (seed 0) and psi (seed 1), omega and j scaled to rms 1. First level at lambda dt = 0.25: 35 steps, then five halvings.
- Relative drift (E and <omega psi> by E_0, 1/2 <psi^2> by its initial value):

  | steps | E         | <omega psi> | 1/2 <psi^2> |
  |-------|-----------|-------------|-------------|
  | 35    | -4.20e-9  | -1.42e-9    | -1.31e-8    |
  | 70    | -1.77e-10 | -7.41e-11   | -4.90e-10   |
  | 140   | -8.35e-12 | -4.17e-12   | -2.02e-11   |
  | 280   | -4.38e-13 | -2.46e-13   | -9.40e-13   |
  | 560   | -2.57e-14 | -1.49e-14   | -4.94e-14   |
  | 1120  | ~1e-15    | ~1e-15      | ~4e-15      |

- <omega psi> ratios 19.2, 17.8, 16.9, 16.5, approaching 16 from above; asserted within 30%. E and <psi^2> start with larger ratios (RK4 damps oscillations, |R(iz)|^2 ~ 1 - z^6/72 per step, a dt^5 effect over the run) and are only bounded by drift_0 16^-i + 1e-14. For other initial data the <psi^2> drift changes sign and its ratios mean nothing.
- Controls (sign flips in `mhd2d.nonlinear`, all six levels; "conv." = shrinks to roundoff):

  | flip      | E              | <omega psi>   | 1/2 <psi^2> |
  |-----------|----------------|---------------|-------------|
  | Lorentz   | 4.69e-3, flat  | conv.         | conv.       |
  | induction | -5.79e-3, flat | 6.75e-3, flat | conv.       |

  Same pattern as the sign table of 12-30 (nonlinear at an instant). In the test the induction flip stops at the <omega psi> assert; its E value is from a scratch run.

### test_budget_mhd (nu = 1e-3, eta = 3e-3, T = 1, 64 steps, 16 segments, Simpson)
- omega rms 1, j rms 2: unequal on purpose, with equal amplitudes a nu/eta swap would barely show.
- Relative residuals: E 9.8e-10, <omega psi> 3.2e-7, 1/2 <psi^2> 1.6e-8 (tolerances 1e-8, 3e-6, 1e-7). Changes over the run: E -13%, <psi^2> -21%.
- <omega psi> GROWS (+4.4e-4), because <omega j> < 0 throughout. Allowed: its budget has no fixed sign.
- The <omega psi> and <psi^2> residuals are mostly quadrature error: at 256 steps, 16 -> 32 -> 64 samples gives 2.6e-7, 1.6e-8, 1.2e-9 for <omega psi>, about fourth order.
- Controls: nu and eta swapped in the E integral, 0.4029; eta <j^2> dropped, residual -9.531e-3 = -eta int <j^2> dt (0.901 relative). Scratch run only: nu for eta in the <psi^2> integral, 0.667 = 1 - nu/eta.

### Mistakes worth not repeating
- Stale variable, twice: dE used psi from the INITIAL state (E stuck at 0.524), <omega j> used the initial omega. A drift that does not shrink with dt is never a time-stepping error: suspect the measurement or the equations.
- `Ch` first computed <omega j> (the budget's right-hand side) instead of <omega psi>: stuck at 0.187.
- Sign of the <omega psi> integral: residual 2.0000. Exactly 2 means a flipped sign; the stale omega alone gave 1.47, not a recognisable number, which points to wrong data.
- `np.mean(j*2)` for `np.mean(j**2)`: j has zero mean, so the "rms" was the root of roundoff, B became enormous and `lamex` asked for so many steps that the test ran for minutes without finishing.
- Same seed for omega and psi: correlated fields, <omega psi> ratios 37 and 48.
- psi at rms 1 instead of j: E_M / E_K ~ 400, 650 steps at the first level, and an E test nearly blind to the kinetic part.
- Script code at module level in helpers.py and test files runs at every pytest import.

Conservation and budgets say nothing about resolution: the truncated system satisfies them at N = 24.
Full suite: 280 passed, 3 warnings (the known nan at lambda dt = 7).

### Open
- `drift_helper_mhd` has no cap on n0; an assert would make a bad initial state fail at once instead of hanging.
- `Ch` does not use its `grid` argument; unused `laplacian` import in diagnostics.py.
- Carried: NSE docstrings on `mhd2d.nonlinear` and `solve_mhd`; test_psizero at 1e-15; swapped `j_hat_hand_0`/`_1` names; unused imports in test_mhd.py; `axes` in the if_step docstring; `jacobian` argument names; errstate around lambda dt = 7.
NEXT: Orszag-Tang, the Phase 2 gate. Incompressible references only (Orszag & Tang 1979; Biskamp & Welter 1989; Politano, Pouquet & Sulem 1989). Fix the initial condition in our sign conventions on paper first, then a resolution study: E(k) must fall off before the cutoff when the current sheets are thinnest.
