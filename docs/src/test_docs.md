# Test suite

This page describes the tests in `test/`: what each test checks, the independent reference it is compared against, and where its parameters and tolerances come from. It is written for physicists who use the package and for reviewers who judge whether the tests cover the package and are justified.

The tests T01 to T29 have one file each. Findings of the tests (B01 to B35) are recorded in `bug.md` at the root of the repository, and open points link to their GitHub issue.

## Overview

| Folder | Tests |
|---|---|
| `test/unitempo/`: the uniTEMPO algorithm | T01, T12, T13, T14, T28 |
| `test/process_tensors/`: constructors and operations on process tensors | T02 to T11, T25, T29 |
| `test/physics_benchmarks/`: complete calculations against exact solutions | T15 to T24 |
| `test/extensions/`: the ITensors and OrdinaryDiffEq extensions | T26, T27 |

```
julia --project=. test/runtests.jl              # every test except the extension tests
julia --project=. -e 'using Pkg; Pkg.test()'    # every test
```

Each file also runs on its own. The extension tests need ITensors and OrdinaryDiffEq, which only the test target installs. The exact references are built in `test/exact_references.jl` with plain linear algebra, without calling UniformTEMPO.

**Principles.**
1. **Independent references.** Results are compared with closed forms, exact solutions of finite-environment models, or exact identities, never with another output of the package that could share their error.
2. **Foundations first.** `compute_η` and the constructors of exact process tensors, which later tests use as references and fixtures, are validated first ([T01](@ref T01), [T02](@ref T02)).
3. **One error source per tolerance.** Each tolerance is set by one controlling quantity, stated in a comment next to the assertion ([Error model and tolerances](@ref)).
4. **Orders rather than constants.** Errors controlled by Δt are checked through their order of convergence, errors controlled by `tol` through their decrease with `tol`.
5. **No vacuous checks.** Orderings and agreements are paired with a check that the compared quantities are neither negligible nor equal by construction.
6. **Seeded randomness.** Random inputs are drawn after `Random.seed!`; bounds that depend on the draw were set over twenty or more seeds.
7. **Open problems stay visible.** Known defects are tested with `@test_broken` and linked to an issue instead of being hidden by a loose tolerance.

Not covered: the examples `cubic_lattice_emitters.jl`, `spin_boson_shiba.jl` and `spin_boson_ohmic_quench.jl` (expensive, or without an exact reference), systematic convergence studies, element types other than `Float64` and `ComplexF64`, and performance.

## Theoretical background

The package treats a system coupled linearly to a Gaussian bosonic bath, ``H = H_S + s \otimes B + H_B``. The bath enters only through its correlation function ``\alpha(t) = \mathrm{Tr}_B[B(t)B(0)\rho_B]`` [Feynman and Vernon 1963](@ref test-references).

### Influence functional and time discretisation

On a grid of step Δt, a Liouville path is a sequence of matrix elements ``\rho[i_k, j_k]``, with the index μ = i + (j − 1)d. In the eigenbasis of ``s`` it has ``\Delta s_k = s_{i_k} - s_{j_k}`` and ``\Sigma s_k = s_{i_k} + s_{j_k}``, and its influence functional is

```math
F = \exp\Big\{-\sum_{k \ge l} \Delta s_k \big[\mathrm{Re}\,\eta_{k-l}\,\Delta s_l + i\,\mathrm{Im}\,\eta_{k-l}\,\Sigma s_l\big]\Big\}, \qquad
\eta_0 = \int_0^{\Delta t}\!\!\mathrm{d}t_1\!\int_0^{t_1}\!\!\mathrm{d}t_2\,\alpha(t_1 - t_2), \quad
\eta_m = \int_{m\Delta t}^{(m+1)\Delta t}\!\!\mathrm{d}t_1\!\int_0^{\Delta t}\!\!\mathrm{d}t_2\,\alpha(t_1 - t_2),
```

with η₀ returned by `compute_η` as `η[1]` and η_m as `η[m + 1]` [Makri and Makarov 1995](@ref test-references). The tiles are exact integrals, so F is exact for paths that are constant on each step. `exact_gaussian_influence` evaluates the sum without compression and is the reference for path values. F depends on the bath only through α, and on the system only through the eigenvalues of ``s`` along the path.

### Splitting and compression

When ``H_S`` does not commute with ``s``, each step is split symmetrically: half a step of ``H_S``, one step of the influence functional, half a step of ``H_S``. The global error of this second-order splitting is of order Δt² at fixed final time [Strang 1968](@ref test-references). The same symmetric splitting is used for non-commuting coupling operators in `uniTEMPO` [Link 2026](@ref test-references) and for two environments combined with `+` [Cygorek et al. 2022](@ref test-references); a time-dependent ``H_S(t)`` is evaluated at the midpoint of each half step. The prefactor of Δt² depends on the model and the observable, so the tests check the order of convergence rather than a constant.

`uniTEMPO` contracts the discrete influence functional into a uniform process tensor [Link, Tu and Strunz 2024](@ref test-references): a transfer tensor `q` (indices auxiliary out, system out, auxiliary in, system in), a boundary vector `v_r` for the initial bath state and `v_l` for the bath trace. ``Q`` denotes `q` as a matrix of size χd², with χ the bond dimension. Two approximations enter: the memory cutoff ``n_c``, chosen automatically by default, and an SVD compression at every contraction, which by default discards the smallest singular values up to a fraction `tol` of their sum. The resulting error is controlled by `tol` but not equal to it. At fixed `tol` it can also grow as Δt shrinks, for reasons not yet established ([issue #3](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/3)). Tests that measure the Trotter error therefore choose `tol` small enough that the compression error is negligible at every Δt they compare.

### Exact references

**Exponential correlation function.** For ``\alpha(\tau) = g^2 e^{-z\tau}`` (τ ≥ 0, ``z = \kappa + i\Omega``) the tiles and the double integral of a constant path are elementary:

```math
\eta_0 = g^2\Big[\frac{\Delta t}{z} - \frac{1 - e^{-z\Delta t}}{z^2}\Big], \quad
\eta_m = g^2\, \frac{(1 - e^{-z\Delta t})^2\, e^{-z(m-1)\Delta t}}{z^2}, \quad
\Phi(t) = \int_0^t\!\!\mathrm{d}t_1\!\int_0^{t_1}\!\!\mathrm{d}t_2\,\alpha(t_1 - t_2) = g^2\Big[\frac{t}{z} - \frac{1 - e^{-zt}}{z^2}\Big].
```

**Pure dephasing.** For ``s = \sigma_z`` and ``H_S = 0`` the populations are conserved and ``\rho_{12}(t) = \rho_{12}(0)\exp[-4\,\mathrm{Re}\,\Phi(t)]`` [Breuer and Petruccione 2002](@ref test-references). For the zero-temperature Ohmic bath ``\alpha(t) = a\omega_c^2/(1 + i\omega_c t)^2`` this is ``(1 + \omega_c^2 t^2)^{-2a}``.

**Finite environments.** A system with a finite environment has the exact joint propagator ``e^{-iHt}`` or ``e^{\mathcal{L}t}``, computed with dense linear algebra. 𝓛 is assembled from the matrix form of the master equation, not from Kronecker-product identities, so that a vectorisation convention shared with the package cannot cancel an error.

**Pseudomodes.** ``\alpha(t) = g^2 e^{-\kappa\lvert t\rvert - i\Omega t}`` is the correlation function of ``B = g(a + a^\dagger)`` for a mode in the vacuum damped by ``L = \sqrt{2\kappa}\,a``. Since F depends on the environment only through α, the reduced dynamics and all multi-time correlation functions of the system equal those of the GKSL model [Garraway 1997; Tamascelli et al. 2018; Smirne et al. 2022](@ref test-references)

```math
H = H_S \otimes 1 + g\, s \otimes (a + a^\dagger) + \Omega\, 1 \otimes a^\dagger a, \qquad L = \sqrt{2\kappa}\; 1 \otimes a .
```

The only approximation is the truncation of the mode to ``N_b`` Fock states, chosen so that raising it changes the reference far below the tolerance of the test.

**Quantum regression and resolvents.** In the joint Markovian model the quantum regression theorem is exact. With ``O`` the superoperators of system operators extended to the mode, ``v`` the joint state, ``\mathrm{Tr}`` the joint trace and ``\mathcal{G}(\omega) = -(\mathcal{L} + i\omega)^{-1}``:

```math
c(t) = \mathrm{Tr}[O_2\, e^{\mathcal{L}t} O_1 v], \quad
C(\omega) = \int_0^\infty\!\! \mathrm{d}t\, e^{i\omega t} c(t) = \mathrm{Tr}[O_2\, \mathcal{G}(\omega)\, O_1 v], \quad
\chi(\omega) = i\,\mathrm{Tr}[O_2\, \mathcal{G}(\omega) [o_1, \rho_{ss}]], \quad
R = \mathrm{Tr}[O_4\, \mathcal{G}(\omega_{34})\, O_3\, e^{\mathcal{L}t_{23}} O_2\, \mathcal{G}(\omega_{12})\, O_1 v].
```

These hold for ω ≠ 0; at ω = 0 the stationary mode has a pole.

**Thermal equilibrium.** For a Hermitian ``A`` in equilibrium at inverse temperature β, with the spectrum ``S(\omega) = 2\,\mathrm{Re}\,C(\omega)``, detailed balance and the fluctuation–dissipation theorem read [Kubo 1966](@ref test-references)

```math
S(-\omega) = e^{-\beta\omega} S(\omega), \qquad S(\omega) = 2\left[n_B(\omega) + 1\right] \mathrm{Im}\,\chi(\omega), \qquad n_B(\omega) = (e^{\beta\omega} - 1)^{-1}.
```

## Error model and tolerances

| Source | Bound used in the tests |
|---|---|
| floating-point rounding | 1e-12 to 1e-10 for quantities of order one |
| quadrature of η (absolute tolerance 1e-7 per tile) | ``4 \cdot 2\times 10^{-7}\, n(n+1)/2`` on the relative error of F after n steps |
| SVD compression and memory cutoff | C · `tol`, and the error must fall as `tol` falls |
| Trotter splitting | C · Δt², with the order checks below |
| Krylov eigensolver | residual divided by the gap ``\lvert 1 - \lambda_2 \rvert`` of ``Q``, which shrinks with Δt |
| ODE solver | its absolute tolerance |
| truncation of a reference (Fock cutoff, fine time step) | refined until the change is far below the tolerance |

### How the bounds were set

Theory fixes the scaling of C · `tol` and C · Δt² but not C, which depends on the model, the observable and the sampled paths. C was set from the largest value observed when the test was written, with a margin: a factor of about 1.4 to 3.5 for Trotter prefactors; 7 to 30 for path values (1000 · `tol` in [T12](@ref T12) to [T14](@ref T14), one bound for all coupling operators and options); 2 to 4 in [T15](@ref T15); 2 or more on Richardson residuals; 5 or more on the trace drift. These bounds guard the absolute accuracy against regressions. The evidence that the results are correct comes from the checks without a tuned constant: agreement at rounding level where the computation is exact, the order of convergence in Δt, and the decrease with `tol`.

### Convergence-order checks

For an error ``e(\Delta t) = c\,\Delta t^2 + O(\Delta t^3)`` at fixed final time,

```math
\frac{e(\Delta t)}{e(\Delta t/2)} = 4 + O(\Delta t),
```

whereas first order gives 2 and third order 8. The tests assert the band [3, 5] where three steps give two ratios ([T04](@ref T04), [T11](@ref T11)), [3.9, 4.1] in the physics benchmarks, [3.7, 4.3] in [T22](@ref T22), where a higher-order term is visible, and [3.8, 4.2] in [T27](@ref T27). The Richardson combination ``[4\,r(\Delta t/2) - r(\Delta t)]/3`` removes a Δt² term with a common coefficient at all times; where asserted, it must lie closer to the exact result than a tenth or a hundredth of the error at Δt/2.

## Tests of the uniTEMPO algorithm

### [T01: Bath correlation tiles and the exact influence functional](@id T01)

`test/unitempo/t01_compute_eta.jl`: the internal functions `compute_η` and `exact_gaussian_influence`.

The tiles η enter every `uniTEMPO` tensor, and `exact_gaussian_influence` is the reference for the path values of [T12](@ref T12) to [T14](@ref T14). Both use `compute_η`, so an error in it would cancel there; this test checks both against the closed forms of the exponential bath ([Exact references](@ref)). With ``g = 0.5`` and ``\kappa = \Omega = 1`` the memory time is comparable to the bath period, so both parts of α matter; Δt ∈ {0.1, 0.05, 0.01} with n = 50, where the smallest step makes the diagonal tile small, of order Δt².

- Each tile matches to 1e-7 in its real and imaginary part, the absolute tolerance of the quadrature. The diagonal tile, integrated in one dimension at a much tighter tolerance, also matches to a relative 1e-8.
- Constant paths over n steps, to the relative bound ``4 \cdot 2\times 10^{-7}\, n(n+1)/2`` (tile error times ``\lvert\Delta s\rvert, \lvert\Sigma s\rvert \le 2`` times the number of tiles): the σz coherence equals ``e^{-4\,\mathrm{Re}\,\Phi(t)}``; the σz populations equal 1 exactly, since Δs = 0; the coherence for ``s = |1\rangle\langle 1|``, with Δs = Σs = 1, equals ``e^{-\Phi(t)}``, the only constant path that probes Im η.
- A path in ``\rho[1,1]`` up to ``t_1`` and in ``\rho[1,2]`` after: the earlier population displaces the bath, giving ``F = \exp\{-4\,\mathrm{Re}\,\Phi(t - t_1) - 4i\,\mathrm{Im}[\Phi(t) - \Phi(t_1) - \Phi(t - t_1)]\}``. This checks the time ordering of the sum and the Σs term.

*Findings.* The relative check showed that the original two-dimensional quadrature of the diagonal tile lost accuracy at small Δt (B03, [issue #3](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/3)); it is now a one-dimensional integral.

### [T12: Path values of uniTEMPO and the eigenbasis of the coupling operator](@id T12)

`test/unitempo/t12_unitempo_paths.jl`: [`uniTEMPO`](@ref) with one coupling operator, `pt(μ_path)`, the degeneracy filter and rotated coupling operators.

The most direct test of the compression: a path value of the process tensor is the influence functional, which `exact_gaussian_influence` computes with the full memory. The bath of [T01](@ref T01), Δt = 0.1, and twenty random Liouville paths of 400 steps. Random paths can jump between populations and coherences at every step, which samples F far more broadly than a physical trajectory, and they are longer than the memory cutoff. Three values of `tol`, two orders of magnitude apart.

- (a) ``s = \sigma_z`` and (b) the degenerate ``s = \mathrm{diag}(1, 1, -1)``: every path value lies within 1000 · `tol` of the exact one ([How the bounds were set](@ref)), and the largest error decreases strictly with `tol`.
- (b) F depends only on the eigenvalues along the path, so the degenerate operator gives the σz value on the path with level 2 mapped to level 1: same bond dimension, path values equal to 1e-12 (the same influence network).
- (c) For ``s' = V s V^{-1}`` with a random unitary V, the dynamics with ``h' = V h V^{-1}`` and ``\rho_0' = V \rho_0 V^{-1}`` equals ``V \rho(t) V^{-1}`` to 1e-10, as the eigenvalues of s′ agree to rounding. Checked in the single and the list form, for σz and for the degenerate operator, whose degenerate pair has an arbitrary basis.
- The hermiticity check is exact: an ``s`` that is Hermitian only up to rounding is rejected, and accepted as `Hermitian(s)`.

*Findings.* Rotated operators were rejected without a hint (B18); the error message and the docstring now point to `Hermitian(s)`. Whether the check should be approximate is open ([issue #7](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/7)).

### [T13: Input forms and options of uniTEMPO](@id T13)

`test/unitempo/t13_unitempo_options.jl`: input forms, keyword options, input checks and warnings of [`uniTEMPO`](@ref).

The model of [T12](@ref T12)(a) at one `tol`, with twenty random paths of 400 steps.

- (a) Inputs that describe the same computation give the same tensor, path by path, to 1e-12: the correlation function as precomputed tiles η; the list form with one operator and a 1 × 1 correlation matrix; a fixed memory cutoff twice the automatic one, which shows that the memory beyond the cutoff does not matter; `ftype = Float64`.
- (b) Options that change the compression stay within 1000 · `tol` of the exact values: the low-rank SVD with the `:abs` criterion at three values of `tol`, with an error that decreases with `tol`; SVD filtering at filtering tolerances below `tol`, which approaches the default tensor as the filtering tolerance falls.
- (c) `cap_rank` caps the bond dimension at a loss of accuracy; `max_rank` throws, in the single and the list form.
- (d) A non-Hermitian ``s`` and an unknown truncation scheme are rejected. A memory cutoff that is too short gives an error when searched and a warning when fixed. An ``s`` proportional to the identity, or zero, gives the trivial tensor (bond dimension 1, every path value 1, since Δs = 0).

An `ftype` other than `Float64` is not tested, as it cannot finish (B19, [issue #8](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/8)).

*Findings.* An ``s`` proportional to the identity crashed (B20); an unknown truncation scheme gave an undefined-variable error and `max_rank` threw a plain string (B21); the docstring omitted the truncation criteria and the cost of some options (B22). All fixed.

### [T14: Several commuting coupling operators](@id T14)

`test/unitempo/t14_unitempo_commuting.jl`: [`uniTEMPO`](@ref) with commuting coupling operators and a matrix-valued correlation function, and its check of the input sizes.

For commuting ``s_i`` the exponent of F is a sum over pairs (i, j) weighted by ``\alpha_{ij}``. This gives exact identities with single-operator influence functionals from `exact_gaussian_influence`:
- (a) two independent baths on σz act as one bath ``\alpha_1 + \alpha_2``;
- (b) one bath coupled twice to σz, ``\alpha_1 \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}``, acts as σz with ``4\alpha_1``;
- (c) independent baths on σz ⊗ 1 and 1 ⊗ σz give the product of two influence functionals;
- (d) correlated baths ``\alpha_1 \begin{pmatrix} 1 & c \\ c & 1 \end{pmatrix} = \alpha_1 (v v^T + w w^T)``, with ``v = (1, c)`` and ``w = (0, \sqrt{1 - c^2})``, act as independent baths on ``\sigma_z \otimes 1 + c\, 1 \otimes \sigma_z`` and ``\sqrt{1 - c^2}\, 1 \otimes \sigma_z``.

``\alpha_1`` is the bath of [T01](@ref T01); ``\alpha_2`` differs in strength, decay and the sign of its frequency, so that exchanged matrix entries would show; c = 0.6. With twenty random paths of 400 steps per case, the path values lie within 1000 · `tol` of the reference and the error decreases with `tol`; case (d) leaves out the tightest `tol`, where its cost grows large. A correlation matrix of the wrong size is rejected before the memory cutoff is searched (B23, fixed). The matrices here are symmetric; asymmetric cross-correlations are covered by [T22](@ref T22).

*Findings.* Before the fix of B03, cases (a) and (b) stopped at a fixed error for every `tol`, because the quadrature error of η₀ depended on how α was split.

### [T28: Degeneracy filter and commutation check](@id T28)

`test/unitempo/t28_unitempo_helpers.jl`: the internal helpers `degeneracy_filter` and `check_commuting`.

Assertions that predate the suite, moved here unchanged. With one forced degeneracy among 200 random values, the filter leaves at most 199 distinct values and rebuilds the input to 1e-8, a generous bound since the grouped values are restored to an accurate representative. The commutation check, with a default tolerance of 100 · eps relative to the largest squared norm, classifies perturbations just below and just above it correctly, in single and double precision.

## Tests of process tensor operations

### [T02: Process tensors of finite environments](@id T02)

`test/process_tensors/t02_constructors.jl`: the internal constructors `UniformPTMPO_from_hamiltonian`, `UniformPTMPO_from_GKSL` and, through them, `UniformPTMPO_from_channel`.

A finite environment gives an exact process tensor: its bond space is the Liouville space of the environment (``\chi = d_B^2``) and its transfer matrix is the joint propagator with regrouped indices, without Trotter or compression error. These tensors are the fixtures of [T04](@ref T04) to [T11](@ref T11).

- (a) A qutrit with a qubit environment, a random 6 × 6 Hamiltonian and random states; the dimensions differ, so exchanged system and environment indices would show. Reference ``\mathrm{Tr}_B[e^{-iHt}(\rho_S \otimes \rho_B)e^{iHt}]``.
- (b) A qubit with a damped pseudomode in the vacuum, the model of [T16](@ref T16) with ``H_S`` in the joint Hamiltonian; package and reference share the Fock cutoff. Reference ``\mathrm{Tr}_B[e^{\mathcal{L}t}(\rho_S \otimes |0\rangle\langle 0|)]``.

The dynamics agree at every step to 1e-10 (rounding); ``\chi = d_B^2``; the state from `return_full` equals the exact joint state in the documented layout. Environment states of the wrong size and Δt ≤ 0 are rejected.

*Findings.* Δt ≤ 0 was accepted (B06, fixed).

### [T03: The trivial process tensor](@id T03)

`test/process_tensors/t03_trivial_process_tensor.jl`: `UniformPTMPO(d, Δt)`, [`bond_dim`](@ref), [`include_system_hamiltonian`](@ref) and [`evolve`](@ref) with a constant ``H_S``.

Without environment the transfer tensor is the identity and the splitting is exact, so the dynamics must equal ``e^{-iht}\rho_0 e^{iht}`` to rounding. For d = 2 and 3, with a random Hamiltonian and initial state: the keyword `h_s` and the Hamiltonian included in the tensor both match to 1e-10; the bond dimension stays 1 and every path value is 1; including `nothing` returns the same object; the full state is the row vector of ρ(t); Δt ≤ 0 and a Hamiltonian of the wrong size are rejected.

### [T04: Time-dependent system Hamiltonian](@id T04)

`test/process_tensors/t04_time_dependent_hamiltonian.jl`: [`evolve`](@ref) with `h_s` as a function of time, and the default midpoint propagator.

Each step applies the propagator of the first half step, the process tensor and the propagator of the second half step, each evaluated at its midpoint: the global error is of order Δt².

- (a) The trivial tensor with ``h(t) = (1 + \cos\omega t)\,\sigma_x``, ω = 2, which commutes with itself, so ``U(t) = \exp[-i\sigma_x(t + \sin(\omega t)/\omega)]``. The maximum error up to t = 5 at Δt = 0.1, 0.05, 0.025 gives two ratios, both in [3, 5].
- (c) The pseudomode tensor, around which the order of the half steps matters: a function returning a constant matrix gives the states and full state of the matrix to 1e-10.
- `h_s` must return a matrix of the system dimension; the positional time-dependent method is internal (`MethodError`).

A second-order check cannot tell which half step comes first ([issue #6](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/6)); driven convergence with an environment is checked in [T11](@ref T11)(d).

*Findings.* The troubleshooting page calls the error without OrdinaryDiffEq linear, but it is of second order (B07, to be corrected in the documentation). A public positional method for a time-dependent `h_s` was undocumented and is now internal (B08).

### [T05: Dynamical maps and their Choi matrices](@id T05)

`test/process_tensors/t05_channel.jl`: [`channel`](@ref) and [`choi_channel`](@ref), without, with a constant and with a time-dependent `h_s`.

The pseudomode tensor of [T02](@ref T02)(b), Δt = 0.1, 50 steps.

- (a) Without `h_s` the maps equal the exact reduced maps ``\rho \mapsto \mathrm{Tr}_B[e^{\mathcal{L}k\Delta t}(\rho \otimes |0\rangle\langle 0|)]``.
- (b), (c) With ``h_s = 0.5\sigma_x`` and ``h(t) = 0.5\cos(\omega t)\,\sigma_x`` the maps equal the matrices whose columns are [`evolve`](@ref) of the basis matrices (evolve being checked in [T02](@ref T02) to [T04](@ref T04)); a function returning a constant matrix gives the maps of the matrix.
- The Choi matrices equal their definition, with the input in the first Kronecker factor, and are Hermitian, positive semidefinite, of unit trace, with ``I/d`` after tracing out the output.

All to 1e-10: each map is exactly completely positive and trace preserving (unitary half steps around an exact GKSL step), so only rounding enters. Invalid Hamiltonian functions are rejected.

*Findings.* The docstring of `choi_channel` did not state the Choi convention (B09, fixed).

### [T06: Powers and products with channels](@id T06)

`test/process_tensors/t06_algebra.jl`: `pt^y`, `pt * Φ` and `Φ * pt`.

For the pseudomode tensor, ``Q`` is ``e^{\mathcal{L}\Delta t}`` with rows and columns permuted alike, so ``Q^y`` is the same model at step yΔt: an exact reference for non-integer powers.

- (a) One step of `pt^2` equals two steps of `pt`; the step doubles and the boundary vectors are unchanged.
- (b) `pt^0.5` squared gives back ``Q``, and its maps at every half step equal the exact reduced maps at kΔt/2.
- (c) On the trivial tensor, `Φ₁ * pt * Φ₂` applies Φ₂ first: its maps are ``(\Phi_1\Phi_2)^k``. The two unitary channels do not commute, so the order is fixed.
- (d) On the pseudomode tensor the same product equals the exact joint step ``X \mapsto V_1[e^{\mathcal{L}\Delta t}(V_2 X V_2^\dagger)]V_1^\dagger`` with ``V = U \otimes 1``, traced over the mode, which also fixes the system leg (invisible at bond dimension one).
- (e) The identity channel changes nothing on either side; a channel of the wrong size and y ≤ 0 are rejected.

All to 1e-10: exact products, or the Schur-based square root, whose rounding is far below.

*Findings.* `pt^y` accepted y ≤ 0 (B10), and the docstrings of `*` did not say what Φ is or when it acts (B11). Both fixed.

### [T07: Truncation of a process tensor](@id T07)

`test/process_tensors/t07_truncate.jl`: [`UniformTEMPO.truncate`](@ref) and the canonical form of a uniform matrix product state.

`truncate` brings the tensor, as a uniform matrix product state, into canonical form and drops bond indices with singular values below `tol` times the largest [Parker, Cao and Zaletel 2020](@ref test-references). A change of gauge leaves every contraction unchanged; a cut changes the dynamics by an amount that `tol` does not bound.

- (a) With `tol` below every singular value of the pseudomode tensor, the maps and twenty random path values are unchanged to 1e-10 (the accuracy of the iterative canonical form and of the fixed-point eigensolver), with and without the preliminary SVD.
- (b) A redundant tensor holds ``Q`` twice in diagonal blocks, with zero boundary entries on the copy, which is therefore unreachable: `truncate` removes the copy and keeps the dynamics. It is built from the environment part alone, with a small Fock cutoff and the default preliminary SVD; in other variants the canonical form does not converge, although the copy is still removed (B14, [issue #5](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/5)).
- (a′), (c) Real cuts, on the pseudomode tensor and on a `uniTEMPO` tensor of the [T16](@ref T16) model: as `tol` decreases the bond dimension does not fall and the deviation from the uncut dynamics decreases, and the coarsest cut deviates far above rounding. Only orderings are asserted: the deviation scales roughly as √`tol` (B13, [issue #4](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/4)), with no theory for its prefactor.
- After `using UniformTEMPO` the unqualified `truncate` is `Base.truncate`.

*Findings.* The name clashed with `Base.truncate` and the docstring omitted the criterion (B12, fixed); the √`tol` scaling is now documented (B13).

### [T08: Spectrum of the transfer matrix](@id T08)

`test/process_tensors/t08_spectrum.jl`: [`spectrum`](@ref), including `enforce_physical`.

`spectrum` returns the rates ``\gamma = \log(\lambda)/\Delta t`` of the eigenvalues λ of ``Q`` and the eigenvectors R, with ``Q^n = R\,e^{\gamma n\Delta t}R^{-1}``. Rates are compared as multisets, by nearest match in both directions (sorting can swap a complex-conjugate pair through rounding), and the largest frequency times Δt is asserted below π, so that the principal logarithm folds nothing.

- (a) Trivial tensor with a random h, d = 3: the rates are ``-i(E_i - E_j)`` with vanishing real parts, and ``Q`` is reconstructed. Tolerance 1e-12: a normal matrix has well-conditioned eigenvalues.
- (b) Pseudomode tensor: the rates are the eigenvalues of 𝓛, the slowest is zero, all real parts are non-positive, and ``Q`` and ``Q^{10}`` are reconstructed. Tolerance 1e-10: ``Q`` is non-normal, and the conditioning of R limits the accuracy.
- (c) `enforce_physical` sets the slowest rate to zero, keeps only the imaginary part of other rates with a positive real part, and leaves R unchanged; a tensor scaled by 1.1 has growing modes and exercises the clipping.

*Findings.* The docstring gave a wrong formula and omitted the sorting and the rules of `enforce_physical` (B15, fixed).

### [T09: Steady state](@id T09)

`test/process_tensors/t09_steadystate.jl`: [`steadystate`](@ref) with the Krylov solver and with `ED = true`, `return_full`, and the keyword `h_s`.

Reference: the null vector of 𝓛 for the pseudomode tensor, asserted unique and normalised to unit trace, both reduced to the system and as a joint state in the layout of the process tensor.

- Both solvers agree with each other and with the reference and return a Hermitian, positive semidefinite matrix of unit trace, to 1e-10: the Krylov residual divided by the gap of ``Q``; the dense solver is limited by the conditioning of the eigenvectors.
- The full state equals the exact joint state, is invariant under one step of ``Q``, and [`evolve`](@ref) started from it stays there.
- `steadystate(pt; h_s = h)` equals the steady state of `include_system_hamiltonian(pt, h)`: to 1e-12 with the dense solver (the same matrix) and to 1e-10 with the Krylov solver (two random starts).

The test is seeded because the Krylov solver starts from a random vector; the bound follows from the residual and the gap, not from the draw.

### [T10: Multi-time process tensor](@id T10)

`test/process_tensors/t10_process_tensor.jl`: [`process_tensor`](@ref) with and without an initial state, and [`pt_to_choi`](@ref).

The multi-time process tensor maps interventions at chosen steps to the final state [Pollock et al. 2018](@ref test-references); with memory it is not a product of maps. Reference: [`evolve`](@ref) with `return_full = true` up to an intervention, the intervention applied to the system index, then evolve again. The pseudomode tensor with an extra `h_s`, a random initial state, and unitary kicks as interventions; the second kick is not a symmetric matrix, so exchanged input and output indices would show. All contractions are plain loops.

- (a) Identity interventions reproduce evolve.
- (b) A kick at step 10, and kicks at steps 5 and 12 with the final state at step 20, match evolve–kick–evolve.
- (c) The version without initial state, contracted with vec(ρ₀), equals the version with it.
- (d) The stationary process tensor, built from the full steady state, stays at it under the identity intervention.
- (e) The Choi form is Hermitian, positive semidefinite and of unit trace in both layouts; for one step without initial state it equals [`choi_channel`](@ref) with the Kronecker factors exchanged, as the two document opposite orders.
- (f) Unordered and negative steps and a time-dependent `h_s` are rejected.

All to 1e-10: exact products, and in (d) the Krylov steady state of [T09](@ref T09), which is far more accurate.

*Findings.* `process_tensor` threw a plain string and accepted a negative first step (B16, fixed).

### [T11: Floquet process tensor](@id T11)

`test/process_tensors/t11_floquet_process_tensor.jl`: [`floquet_process_tensor`](@ref) and [`steadystate`](@ref) of a Floquet process tensor.

For a Hamiltonian of period ``T = m\Delta t``, the product of the m steps of a period is one uniform tensor with step T [Mickiewicz, Link and Strunz 2026](@ref test-references): its evolution is the stroboscopic evolution, exactly, and its fixed point is the Floquet steady state. A qubit with a damped pseudomode (environment only in the tensor), driven by ``h(t) = \sigma_z + 0.5\cos(\omega t)\,\sigma_x``, which does not commute with itself; T = 2, m = 20, ten periods.

- (a) Stroboscopic states and the full state equal [`evolve`](@ref) with `h_s = h` to 1e-10 (the same products, regrouped).
- (b) A period that is not a multiple of Δt rescales the tensor with `pt^y`; the reference is the pseudomode tensor built directly at the rescaled step.
- (c) The Floquet steady state from both solvers agrees, is a density matrix, and the joint state returns to itself after one period of evolve; within the period the state moves well away from it, so this is not trivial.
- (d) Independent reference: the exact one-period map of the time-dependent joint generator, as midpoint exponentials on a fine grid whose convergence is checked by doubling it, and its unique fixed point. At Δt = T/20, T/40, T/80 the states and the steady state converge at second order, two ratios each in [3, 5]. Both half steps on one side of the tensor would give first order and fail; exchanged half steps keep second order and are not detected ([issue #6](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/6)).
- (e) A period below Δt/2 gives one step per period; T ≤ 0 and invalid Hamiltonian functions are rejected.

*Findings.* T ≤ 0 was accepted and T < Δt/2 failed (B17, fixed).

### [T25: Fourier correlations by Schur decomposition](@id T25)

`test/process_tensors/t25_fourier_schur.jl`: the internal function `two_point_correlations_fourier_schur`.

This variant of [`two_point_correlations_fourier`](@ref) solves the resolvent with a Schur decomposition of ``\log(Q)/\Delta t``. For an exact pseudomode tensor ``\log(Q)/\Delta t`` is 𝓛 itself, so the result is exact up to rounding.

- (a) The pseudomode tensor with a small Fock cutoff matches the exact resolvent of the same model and the diagonalisation version, to a relative 1e-10 (matrix logarithm and triangular solves), from the full steady state and from a product state, at ω of both signs.
- (b) A `uniTEMPO` tensor of the [T19](@ref T19) model matches the diagonalisation version to a relative 1e-10, and the exact resolvent within the Trotter bound of [T19](@ref T19), at Δt = 0.1 only: at smaller steps the compression error dominates at this `tol`, and a tighter `tol` makes the matrix too large for the logarithm.

Both tensors keep χ·d² ≤ 64 (asserted in (b)): Julia's matrix logarithm returns wrong results at random above 64 × 64 (B28, [LinearAlgebra.jl pull request #1803](https://github.com/JuliaLang/LinearAlgebra.jl/pull/1803)). A review before these tests found that this variant used the opposite sign of ω (B32, fixed); comparing both signs with the exact resolvent would show it.

### [T29: Uniform matrix product state helpers](@id T29)

`test/process_tensors/t29_uniform_mps_helpers.jl`: the internal functions `left_orthogonalize`, `right_orthogonalize` and `fixed_points`, used by `truncate`.

Assertions that predate the suite, moved here unchanged with a seed added. On a random tensor the gauge relations of both orthogonal forms hold to 1e-12, the scale of the convergence tolerance of the iterative QR decomposition, and the left and right fixed points are normalised against each other.

## Physics benchmarks

The benchmarks run `uniTEMPO` followed by an evolution or a correlation function, and compare with an exact solution. Unless stated otherwise they use the spin-boson model with a Lorentzian bath: a qubit coupled through ``s = \sigma_x`` to ``\alpha(t) = g^2 e^{-\kappa\lvert t\rvert - i\Omega t}`` with ``g = 0.5``, ``\kappa = \Omega = 1``, the Hamiltonian ``h_s = 0.2\sigma_z + 0.4\sigma_y``, which does not commute with the coupling, and the initial state ``|+\rangle\langle +|``. The coupling is moderate, the memory spans about ten steps at Δt = 0.1, and up to t = 10 the dynamics covers the relaxation. The reference is the pseudomode model, converged in its Fock cutoff far below the tolerances.

### [T15: Pure dephasing](@id T15)

`test/physics_benchmarks/t15_pure_dephasing.jl`: [`uniTEMPO`](@ref) followed by [`evolve`](@ref), including the automatic memory cutoff for a power-law bath.

With ``s = \sigma_z`` and no ``H_S`` the coherence follows a constant path, on which the discrete F is exact: there is no Trotter error, only the compression and the memory cutoff. Reference: ``\rho_{12}(0)\exp[-4\,\mathrm{Re}\,\Phi(t)]`` ([Exact references](@ref)).

- (a) The bath of [T01](@ref T01), Δt = 0.1, 1000 steps, far beyond the memory cutoff, so that the evolution runs mostly on the uniform part of the tensor; three values of `tol`.
- (b) The zero-temperature Ohmic bath, a = 0.1, ``\omega_c = 1``, whose power-law decay is the hardest case for the automatic cutoff; Δt = 0.4, 25 steps, two values of `tol`. At smaller Δt the error at fixed `tol` grows strongly ([issue #3](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/3)); at Δt = 0.4 it follows `tol`.

Checks: the coherence error is at most C · `tol`, with C set per bath; the error falls at least tenfold per hundredfold decrease of `tol`, that is at least as fast as √`tol`, without a tuned constant; the populations stay equal (symmetry σz → −σz) up to rounding of at most 1e-12 per step; the trace deviates by at most 100 · n · `tol` after n steps (linear drift, [issue #9](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/9)); ρ stays Hermitian to 1e-8, an error not set by `tol` that grows with the bond dimension and whose cause is not established.

### [T16: Spin-boson model with a Lorentzian bath](@id T16)

`test/physics_benchmarks/t16_spin_boson_lorentzian.jl`: [`uniTEMPO`](@ref) and [`evolve`](@ref) with an ``H_S`` that does not commute with the coupling. Mirrors `examples/spin_boson.jl`.

Reference: the pseudomode model built with `lindbladian` and propagated with the exact ``e^{\mathcal{L}\delta}``, not with the package's GKSL constructor, so that a shared error cannot cancel. Δt ∈ {0.1, 0.05} at `tol` = 1e-13, where the compression error lies far below the Trotter error and the Richardson residual. A looser `tol` spoils the ratio at the smaller step, and a smaller Δt raises the error at fixed `tol` ([issue #3](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/3)).

- (a) The largest Bloch-vector error up to t = 10 is at most 0.1 · Δt².
- (b) The ratio of the errors lies in [3.9, 4.1].
- (c) The Richardson extrapolation lies closer to the exact result than a tenth of the error at Δt/2.
- (d) The trace deviates by at most 1000 · n · `tol` ([issue #9](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/9)).
- (e) The eigenvalues of ρ(t) are non-negative up to −1e-10.

### [T17: Steady state of the spin-boson model](@id T17)

`test/physics_benchmarks/t17_steadystate_pseudomode.jl`: [`steadystate`](@ref) on a `uniTEMPO` tensor with ``H_S``.

Reference: the null vector of the pseudomode generator, asserted unique with a clear gap, reduced to the qubit. At Δt ∈ {0.1, 0.05} and the `tol` of [T16](@ref T16):

- (a) the steady-state Bloch vector deviates by at most 0.05 · Δt²;
- (b) the ratio of the deviations lies in [3.9, 4.1];
- (c) the Richardson extrapolation lies closer than a hundredth of the deviation at Δt/2;
- (d) the steady state is Hermitian to 1e-8 and positive semidefinite;
- (e) the Krylov and dense solvers agree to 1e-8, which allows for the gap of ``Q`` shrinking with Δt;
- (f) [`evolve`](@ref) from ``|+\rangle\langle +|`` to long after the relaxation, divided by its trace, gives the steady state of the same tensor to 1e-8: both carry the same Trotter error, so only the solver error remains.

### [T18: Two-time correlations](@id T18)

`test/physics_benchmarks/t18_two_time_correlations.jl`: [`two_point_correlations`](@ref), transient and stationary, with constant and time-dependent `h_s`, and with an operator given as a superoperator.

Reference: quantum regression on the pseudomode model ([Exact references](@ref)), with ``o_1 = \sigma_x`` applied at s = 2, ``o_2 = \sigma_z`` and delays up to 10. For ``h_s + 0.3\sin(1.5t)\,\sigma_z`` the joint equation is integrated with a fourth-order Runge–Kutta method at a step whose doubling changes the result far below the tolerance. Cases: (a) transient; (b) stationary; (c) ``o_1 = \sigma^-`` acting from the right, as a superoperator (σ⁻ is not Hermitian, so the result is not just the conjugate of the left-acting one); (d) time-dependent. In each case the error is at most 0.1 · Δt² and the ratio at Δt ∈ {0.1, 0.05} lies in [3.9, 4.1]. (e) A constant function as `h_s` gives the matrix result to 1e-12.

### [T19: Two-point correlations and susceptibility in frequency](@id T19)

`test/physics_benchmarks/t19_fourier_correlations.jl`: [`two_point_correlations_fourier`](@ref), stationary and transient, and [`susceptibility`](@ref).

Reference: the resolvent formulas for C(ω), with ``o_1 = \sigma_x`` and ``o_2 = \sigma_z``, and χ(ω), with ``o_1 = o_2 = \sigma_x``, on 50 frequencies in [−5, 5] that avoid the pole at ω = 0. The package transforms with ``\log(Q)/\Delta t`` [Garbellini et al. 2026](@ref test-references), which differs from 𝓛 at order Δt². The largest error is at most 0.4 · Δt² (values up to a few units), and the ratio at Δt ∈ {0.1, 0.05} lies in [3.9, 4.1]. Frequencies of both signs fix the convention ``e^{+i\omega t}``, set in a review before these tests (B31).

### [T20: Three- and four-point correlations in frequency](@id T20)

`test/physics_benchmarks/t20_multi_time_fourier.jl`: [`three_point_correlations_fourier`](@ref) and [`four_point_correlations_fourier`](@ref), stationary and transient. Mirrors `examples/multi_time_correlations_fourier.jl`.

Reference: the multi-time resolvent formula, with a resolvent for each transformed interval and ``e^{\mathcal{L}t_{23}}`` for the waiting time. As in the example, ``o_1 = \sigma_x`` and ``o_3 = \sigma_z`` act from the right (superoperators), ``o_2 = \sigma^-`` and ``o_4 = \sigma_x`` from the left (plain matrices). Two different 20-point grids without zero: a transposed result would be wrong at order one, so the comparison fixes the documented axis order (rows: second frequency, columns: ω₁₂). Waiting times 0 and 2. The error is at most 1.0 · Δt² (values up to a few units) and the ratio lies in [3.9, 4.1]; plain operators equal their left-acting superoperators; the default `h_s = nothing` and grids of different lengths work.

*Findings.* The default `h_s = nothing` failed (B33), and grids of different lengths were rejected because of a transposed allocation (B34). Both fixed.

### [T21: Two independent baths](@id T21)

`test/physics_benchmarks/t21_two_independent_baths.jl`: `+`, `truncate` of a combined tensor, [`uniTEMPO`](@ref) with two non-commuting operators, and the time steps accepted by `+`. Mirrors "Combining two environments" on the [Advanced](advanced.md) page.

A qubit coupled through σx and σz to two independent baths with ``\alpha(t) = 0.2\, e^{-\lvert t\rvert - it}``, with the ``h_s`` above. Reference: one pseudomode per bath, propagated in matrix form by a Taylor series per step (`gksl_propagate`, checked against the dense exponential at a small cutoff). `tol` = 1e-12, needed for the ratios of (a) and (b) to lie in the band.

- (a) `pt1 + pt2`: the bond dimension is the product; the error is at most 0.1 · Δt²; the ratio lies in [3.9, 4.1]; the Richardson residual is below a tenth of the error at Δt/2.
- (b) `uniTEMPO([σx, σz], Δt, diag(α, α), tol)`: the error is at most 0.1 · Δt² and the ratio lies in [3.9, 4.1]. No Richardson check: at this `tol` the compression at the internal half step leaves a visible remainder.
- (c) `truncate` on the documentation example: the bond dimension falls, and the change of the dynamics is at most 100 · √`tol` and decreases from the coarser to the finer cut (B13).
- (d) `+` accepts steps in a ratio of 1 or 2 only; a step and its double give a tensor with the larger step, within the bound of (a).

*Findings.* `+` of a step and its double returned the smaller step, so that `evolve` applied ``h_s`` over half of each step (B24, fixed, [issue #10](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/10)).

### [T22: Jaynes–Cummings coupling to a thermal mode](@id T22)

`test/physics_benchmarks/t22_jaynes_cummings_thermal.jl`: [`uniTEMPO`](@ref) with two non-commuting operators and complex cross-correlations. Mirrors `examples/jaynes_cummings.jl` and the example of [Link 2026](@ref test-references).

The coupling ``g(\sigma^- \otimes a^\dagger + \sigma^+ \otimes a)`` is ``\sigma_x \otimes B_1 + \sigma_y \otimes B_2`` with ``B_1 = g(a + a^\dagger)/2`` and ``B_2 = ig(a - a^\dagger)/2``. For a thermal mode damped by ``\sqrt{2\gamma(1 + \bar n)}\,a`` and ``\sqrt{2\gamma\bar n}\,a^\dagger``,

```math
\alpha(t) = \frac{1}{4}\begin{pmatrix} \alpha_0(t) & -i\alpha_1(t) \\ i\alpha_1(t) & \alpha_0(t) \end{pmatrix}, \qquad
\alpha_{0,1}(t) = g^2 (1 + \bar n)\, e^{-\gamma\lvert t\rvert - i\Omega t} \pm g^2 \bar n\, e^{-\gamma\lvert t\rvert + i\Omega t}.
```

The off-diagonal entries differ in sign, so a transposed matrix would change the dynamics. γ = 2, Ω = 2, g = 1, ``\bar n = 0.25``, ``h_s = 0.5\sigma_x``, t ≤ 5: the coupling is comparable to the damping rate, far from the weak-coupling limit, at finite temperature. Reference: the exact GKSL model of qubit and thermal mode. At Δt ∈ {0.1, 0.05} and `tol` = 1e-12: the error is at most 0.1 · Δt²; the ratio lies in [3.7, 4.3], wider than in [T16](@ref T16) because a higher-order term, unchanged by a tighter `tol`, is visible at Δt = 0.1, while first order is still excluded; the Richardson residual is below a tenth of the error at Δt/2; the trace drift is bounded as in [T16](@ref T16); the eigenvalues of ρ(t) are non-negative up to −1e-10.

### [T23: Fluctuation–dissipation theorem for a thermal Ohmic bath](@id T23)

`test/physics_benchmarks/t23_fdt_ohmic.jl`: [`susceptibility`](@ref) and [`two_point_correlations_fourier`](@ref) in thermal equilibrium. Mirrors `examples/spin_boson_fdt.jl`.

In equilibrium, the correlation function and the susceptibility of ``A = \sigma_x`` satisfy detailed balance and the fluctuation–dissipation theorem ([Exact references](@ref)). The relations connect two different outputs, ``S = 2\,\mathrm{Re}\,C`` and Im χ, and need no exact solution of the model; the test file derives them in the package convention. An Ohmic bath with ``a = 0.2``, ``\omega_c = 5``, at β = 1,

```math
\alpha(t) = \frac{a}{\pi}\left(\frac{\omega_c}{1 + i\omega_c t}\right)^{2} + \frac{2a}{\pi\beta^{2}}\, \mathrm{Re}\,\zeta\!\left(2, \frac{1 + \beta\omega_c + i\omega_c t}{\beta\omega_c}\right),
```

with ``h_s = \sigma_z``, `tol` = 1e-9, Δt ∈ {0.1, 0.05}, and ``0.5 \le \lvert\omega\rvert \le 5``: near ω = 0 the stationary pole and the divergence of ``n_B`` amplify the rounding of the poorly conditioned eigendecomposition of ``Q``.

- Both relations hold to 1e-4 at both steps, for a spectrum of order one; the bound is calibrated, as the deviation mixes Trotter and compression errors.
- The spectrum reaches at least 1, at the absorption peak near the splitting of ``h_s``, so the relations are not met by small numbers.
- The deviation from the fluctuation–dissipation theorem at least halves from Δt = 0.1 to 0.05.

*Findings.* `examples/spin_boson_fdt.jl` evaluates both sides at −ω, where they disagree (B35, to be corrected in the example).

### [T24: Other combinations of two environments](@id T24)

`test/physics_benchmarks/t24_combine_variants.jl`: the internal functions `triangular_combine` and `combine_no_trotter`, on the model and reference of [T21](@ref T21).

- `triangular_combine` combines as `+` does, keeping only products of singular values ``s^{(1)}_i s^{(2)}_j`` above a cut relative to the largest. At cut 0 it equals `+`: same bond dimension, dynamics to 1e-8 (rounding of the canonical gauge). At finite cuts the bond dimension falls, the change of the dynamics is at most 1000 · √cut and decreases with the cut (as for `truncate` in [T07](@ref T07)), and at the finest cut the error is within the bound of [T21](@ref T21). On the documentation example it changes the dynamics by at most three times as much as `truncate(pt1 + pt2)` at the same cut; this comparison uses a moderate bond dimension because `truncate` takes hours at large ones (B27, [issue #11](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/11)).
- `combine_no_trotter` builds ``\exp(\log Q_1 \otimes 1 + 1 \otimes \log Q_2)``, which for exact pseudomode tensors is the exact two-mode propagator at any Δt. It must equal the two-mode model at the same cutoff to 1e-12, while `+` of the same tensors is off by a visible Trotter error; on `uniTEMPO` tensors, kept at χ·d² ≤ 64 because of the matrix logarithm (B28), the error must be within the bound of [T21](@ref T21). These checks are `@test_broken`: the function is written for another index order of `q` and fails on every input (B25, [issue #12](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/12)); with the correction proposed there they pass.
- A step changed with `^` differs from the nominal one by rounding: `+` and `triangular_combine` accept it (B26, fixed), and `combine_no_trotter` is broken there as above. Different steps are rejected.

## Extension tests

### [T26: Export to ITensors](@id T26)

`test/extensions/t26_itensors_export.jl`: [`to_ITensor`](@ref) and the type `UniformPTMPOITensor`. Mirrors `examples/itensors_export.jl`.

- (a) Loading ITensors defines and exports `UniformPTMPOITensor`, and `to_ITensor` returns it with the dimension and step of the tensor.
- (b) The indices have the documented dimensions, tags and prime levels; the entries of `q`, `v_l` and `v_r` are copied exactly; the combiner maps μ = i + (j − 1)d to the pair (i, j).
- (c) Five steps of contraction in ITensors reproduce [`evolve`](@ref), with the transfer tensor in Liouville and in Hilbert-space form, to 1e-12 (rounding).

The type is evaluated into UniformTEMPO when the extension loads, which breaks the precompilation of packages that load both UniformTEMPO and ITensors; the check that it belongs to UniformTEMPO is `@test_broken` (B29, [issue #13](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/13)).

*Findings.* The docstring converted to Hilbert space with the wrong combiner (B30, fixed).

### [T27: ODE backend for the local propagator](@id T27)

`test/extensions/t27_ode_backend.jl`: the OrdinaryDiffEq backend of the local propagator for a time-dependent `h_s`.

A qubit in a rotating field, ``h(t) = \frac{\omega_0}{2}\sigma_z + \frac{\Omega}{2}(\cos\omega t\,\sigma_x + \sin\omega t\,\sigma_y)``, does not commute with itself, but the rotating frame gives ``U(t) = e^{-i\omega t\sigma_z/2}\, e^{-i[(\omega_0 - \omega)\sigma_z + \Omega\sigma_x]t/2}``. With the trivial tensor, [`evolve`](@ref) gives the system dynamics alone.

- (a) Loading OrdinaryDiffEq switches the default backend from the midpoint rule to the ODE solver.
- (b) One step with a constant Hamiltonian equals ``\bar W \otimes W``, ``W = e^{-iH\Delta t}``, to the default absolute tolerance of the solver, 1e-6.
- (c) The ODE backend matches the closed form at every step to the solver tolerance; with the midpoint backend the error falls by a factor in [3.8, 4.2] per halving of Δt (second order, with a relative correction of order Δt²).
- (d) The previous backend is restored at the end, since the switch affects the whole session; the test runs last.

## [References](@id test-references)

- **Breuer and Petruccione 2002.** H.-P. Breuer, F. Petruccione, *The Theory of Open Quantum Systems* (Oxford University Press, 2002).
- **Cygorek et al. 2022.** M. Cygorek et al., Nat. Phys. **18**, 662 (2022), [doi:10.1038/s41567-022-01544-9](https://doi.org/10.1038/s41567-022-01544-9).
- **Feynman and Vernon 1963.** R. P. Feynman, F. L. Vernon, Ann. Phys. **24**, 118 (1963), [doi:10.1016/0003-4916(63)90068-X](https://doi.org/10.1016/0003-4916(63)90068-X).
- **Garbellini et al. 2026.** M. Garbellini, K. Mickiewicz, V. Link, A. Eisfeld, W. T. Strunz, J. Chem. Phys. **164**, 184104 (2026), [doi:10.1063/5.0331783](https://doi.org/10.1063/5.0331783).
- **Garraway 1997.** B. M. Garraway, Phys. Rev. A **55**, 2290 (1997), [doi:10.1103/PhysRevA.55.2290](https://doi.org/10.1103/PhysRevA.55.2290).
- **Kubo 1966.** R. Kubo, Rep. Prog. Phys. **29**, 255 (1966), [doi:10.1088/0034-4885/29/1/306](https://doi.org/10.1088/0034-4885/29/1/306).
- **Link 2026.** V. Link, [arXiv:2603.23432](https://arxiv.org/abs/2603.23432) (2026).
- **Link, Tu and Strunz 2024.** V. Link, H.-H. Tu, W. T. Strunz, Phys. Rev. Lett. **132**, 200403 (2024), [doi:10.1103/PhysRevLett.132.200403](https://doi.org/10.1103/PhysRevLett.132.200403).
- **Makri and Makarov 1995.** N. Makri, D. E. Makarov, J. Chem. Phys. **102**, 4600 (1995), [doi:10.1063/1.469508](https://doi.org/10.1063/1.469508).
- **Mickiewicz, Link and Strunz 2026.** K. Mickiewicz, V. Link, W. T. Strunz, Phys. Rev. Lett. **136**, 200201 (2026), [doi:10.1103/5z1m-122d](https://doi.org/10.1103/5z1m-122d).
- **Parker, Cao and Zaletel 2020.** D. E. Parker, X. Cao, M. P. Zaletel, Phys. Rev. B **102**, 035147 (2020), [doi:10.1103/PhysRevB.102.035147](https://doi.org/10.1103/PhysRevB.102.035147).
- **Pollock et al. 2018.** F. A. Pollock et al., Phys. Rev. A **97**, 012127 (2018), [doi:10.1103/PhysRevA.97.012127](https://doi.org/10.1103/PhysRevA.97.012127).
- **Smirne et al. 2022.** A. Smirne, D. Tamascelli, J. Lim, M. B. Plenio, S. F. Huelga, Open Syst. Inf. Dyn. **29**, 2250019 (2022), [doi:10.1142/S1230161222500196](https://doi.org/10.1142/S1230161222500196).
- **Strang 1968.** G. Strang, SIAM J. Numer. Anal. **5**, 506 (1968), [doi:10.1137/0705041](https://doi.org/10.1137/0705041).
- **Tamascelli et al. 2018.** D. Tamascelli, A. Smirne, S. F. Huelga, M. B. Plenio, Phys. Rev. Lett. **120**, 030402 (2018), [doi:10.1103/PhysRevLett.120.030402](https://doi.org/10.1103/PhysRevLett.120.030402).
