# UniformTEMPO.jl test plan (SciPost Codebases submission)

Branch `test/2-scipost`, drafted 2026-12-07 against commit `da3dd91`. Status: **reviewed 2026-12-07**; the decisions are in sections 8.7 and 9.

This document is the specification for the preliminary test suite. Each entry gives everything needed to implement it: the functions covered, the setup, the reference it is compared against, the checks and where the tolerances come from. Tests are listed in the order they are to be implemented.

## 1. Size and structure

The suite has **25 core tests and 2 extension tests**, split into two tiers:

- **Unit tests**: one function or feature against a closed-form result, an exact identity, or an algebraic property. Fast (seconds).
- **Physics benchmarks**: a full calculation compared against an exact independent solution or an exact physical relation. These mirror the examples and the papers.

This is enough for a preliminary suite because:

1. Every exported function is checked at least once against a reference the package did not compute (see the coverage map, section 5). Most are checked twice: once as a unit and once inside a benchmark.
2. It matches what SciPost Codebases asks for: unit tests of the elementary functions plus higher-level physics applications a reader can run and check.
3. One test is one reviewed commit. About 25 review cycles keep each failure easy to localise without turning review into a chore.
4. At roughly 5–15 s per test, the full suite stays within a few minutes.

What it does not cover yet is listed in section 7.

## 2. Priorities

| Priority | Content | Tests |
|---|---|---|
| P0 | internal functions that later tests use as references or fixtures | T01–T02 |
| P1 | exported functions: unit tests | T03–T14 |
| P1 | exported functions: physics benchmarks | T15–T23 |
| P2 | internal functions with user relevance | T24–T25 |
| P3 | package extensions | T26–T27 |

P0 comes before the exported functions for a dependency reason. `compute_η` is used both by `uniTEMPO` and by `exact_gaussian_influence`, and the existing test compares those two against each other, so an error in `compute_η` would cancel out. Likewise, `UniformPTMPO_from_GKSL` is the cheapest source of a physical, non-trivial process tensor for the unit tests. Both get validated against closed-form or plain linear-algebra results first.

## 3. Conventions and shared references

**Vectorisation.** Column-major `vec(ρ)`. The superoperator of `ρ ↦ AρB` is `kron(transpose(B), A)`. A left-acting operator `o` is `kron(I, o)` and a right-acting one is `kron(transpose(o), I)`. The Liouville index of `ρ[i,j]` is `i + (j-1)d`.

**System–bath ordering.** Composite Hilbert spaces are `kron(system, bath)`, with the bath index running fastest. This is the convention of `UniformPTMPO_from_channel` and of the examples.

**Pseudomode model.** A bath correlation function (BCF) `α(t) = g² exp(−κ|t| − iΩt)` coupled through a system operator `s` is reproduced exactly by a single damped bosonic mode:

    H = h_s ⊗ I + g s ⊗ (a + a†) + Ω I ⊗ a†a,    L = √(2κ) I ⊗ a,    mode initially in |0⟩⟨0|.

Its generator in vectorised form is

    𝓛 = −i(I ⊗ H − Hᵀ ⊗ I) + Σ_L [ conj(L) ⊗ L − ½ I ⊗ L†L − ½ (L†L)ᵀ ⊗ I ].

The Fock cutoff `Nb` is chosen so that the reference changes by less than 1e-10 when it is raised by 2; each benchmark asserts this once.

**Exact references**, all computed with plain linear algebra in the test, never through package functions:

- Reduced dynamics: `ρ_S(t) = Tr_B[ e^{𝓛t} (ρ_S(0) ⊗ ρ_B) ]`.
- Steady state: the null vector of `𝓛`, normalised and reduced.
- Two-time correlation: `⟨o₂(t+s) o₁(s)⟩ = Tr[ (o₂⊗I) e^{𝓛t} ( (o₁⊗I) e^{𝓛s} ρ(0) ) ]`.
- Half-sided Fourier transform (package convention `∫₀^∞ dt e^{+iωt}`):
  `C(ω) = −Tr[ O₂ (𝓛 + iω)⁻¹ O₁ ρ_ss ]`, with `O` the superoperators extended by the bath identity. Valid for ω ≠ 0; when `⟨o₂⟩⟨o₁⟩ ≠ 0` both sides share the pole at ω = 0.
- Susceptibility: `χ(ω) = −i Tr[ (o₂⊗I) (𝓛 + iω)⁻¹ [o₁⊗I, ρ_ss] ]`.
- Multi-time: `R(ω₁₂, T, ω₃₄) = Tr[ O₄ G(ω₃₄) O₃ e^{𝓛T} O₂ G(ω₁₂) O₁ ρ_ss ]`, with `G(ω) = −(𝓛 + iω)⁻¹`.

**Closed forms for an exponential BCF** `α(τ) = g² e^{−zτ}` (τ ≥ 0, `z = κ + iΩ`, time step Δt):

    η₁ = g² [ Δt/z − (1 − e^{−zΔt})/z² ]                      (diagonal triangle tile)
    η_k = g² (1 − e^{−zΔt})² e^{−z(k−2)Δt} / z²,   k ≥ 2         (square tiles)
    Φ(t) = ∫₀^t dt₁ ∫₀^{t₁} dt₂ α(t₁−t₂) = g² [ t/z − (1 − e^{−zt})/z² ]

**Pure dephasing** (`s = σz`, `h_s = 0`). Populations stay constant and `ρ₁₂(t) = ρ₁₂(0) exp(−4 Re Φ(t))`. For the zero-temperature Ohmic BCF `α(t) = a (ω_c/(1 + iω_c t))²` this gives `Φ(t) = a [ln(1 + iω_c t) − iω_c t]`, hence `ρ₁₂(t)/ρ₁₂(0) = (1 + ω_c² t²)^(−2a)`. The η discretisation is exact for constant paths, so the only errors here are compression and memory cutoff.

**Tolerance policy.** Each tolerance comes from one controlling quantity, stated in a comment:

- floating point, for identities computed by different routes: about 1e-10;
- the `hcubature` absolute tolerance of 1e-7 inside `compute_η`;
- the SVD cutoff `tol` of `uniTEMPO` or `truncate`;
- second-order Trotter error O(Δt²).

Trotter-limited comparisons are run at Δt and Δt/2 and assert an error ratio in [3, 5]. This checks the convergence order rather than relying on a tuned constant. In those runs `tol` is chosen small enough that compression error stays well below the Trotter error at Δt/2.

**Other conventions.** Seeds are set with `Random.seed!` inside each testset, and tests must pass for any seed. Runtime target is ≤ 15 s per test after compilation. Existing assertions in `test/` stay as they are.

## 4. Tests

Each entry lists: **Covers**, **Setup**, **Reference**, **Checks** and **Tolerance**. *Unit* and *Benchmark* give the tier.

### P0: Foundations

**T01: `compute_η` and `exact_gaussian_influence` against closed forms** *(Unit)*
- Covers: `UniformTEMPO.compute_η`, `UniformTEMPO.exact_gaussian_influence`.
- Setup: exponential BCF with g = 0.5, κ = 1, Ω = 1; Δt ∈ {0.1, 0.05, 0.01} (0.01 is the small-Δt case for K11); n = 50.
- Reference: the closed forms for η₁, η_k and Φ (section 3).
- Checks:
  - `compute_η(bcf, Δt, n)` returns n+1 values that match η₁…η_{n+1}.
  - `exact_gaussian_influence(σz, Δt, bcf, path)` equals `exp(−4 Re Φ(nΔt))` for the constant coherence path (index 3 = `ρ[1,2]`).
  - It equals 1 for the constant population paths.
  - With s = diag(1, 0), the coherence path gives `exp(−Φ(nΔt))`, which probes the imaginary part of η.
  - With s = σz, a path in `ρ[1,1]` up to t₁ and in `ρ[1,2]` afterwards gives `exp(−4 Re Φ(t−t₁) − 4i Im[Φ(t) − Φ(t₁) − Φ(t−t₁)])`. This checks the population–coherence term and the time ordering.
- Tolerance: η from the `hcubature` abstol (1e-7 per real and imaginary part); the influence follows from it through the sum over tiles, |Δexponent| ≤ 4·2e-7·n(n+1)/2. The relative accuracy of η₁ (rtol 1e-8) was a `@test_broken` until B03 (issue #3, K11) was fixed on 2026-12-08; it is a `@test` since.

**T02: Constructors from a Hamiltonian or GKSL generator against exact joint evolution** *(Unit)*
- Covers: `UniformTEMPO.UniformPTMPO_from_hamiltonian`, `UniformTEMPO.UniformPTMPO_from_GKSL` and, through both, `UniformTEMPO.UniformPTMPO_from_channel`.
- Setup (Δt = 0.1, n = 50; the system Hamiltonian is inside `H` and `evolve` is called without `h_s`):
  - (a) Qutrit plus a qubit bath, random Hermitian 6×6 `H`, random system and bath states. The dimensions are unequal, so a swap of system and bath indices cannot go unnoticed.
  - (b) Qubit plus a pseudomode, with the T16 model: `s = σx`, `h_s = 0.2σz + 0.4σy`, κ = 1, Ω = 1, g = 0.5, Nb = 6, mode in the vacuum.
  - (c) Rejected inputs: a 4×4 bath state for a 6×6 `H`, and Δt ≤ 0 (B06).
- Reference: `Tr_B[e^{−iHt}(ρ_S⊗ρ_B)e^{iHt}]` for (a) and `Tr_B[e^{𝓛t}(ρ_S⊗|0⟩⟨0|)]` for (b). 𝓛 is built from the master equation by `lindbladian` in `test/exact_references.jl` (D1), not from Kronecker identities.
- Checks:
  - `evolve(pt, ρ_S, n)` equals the reference at all steps.
  - `bond_dim` = (bath dim)², `s_dim` and `delta_t`.
  - In (a), the `return_full` state equals the exact joint state in the process-tensor layout (rows: bath Liouville index, columns: system Liouville index).
  - In (c), an `AssertionError` is raised.
- Tolerance: atol 1e-10 on the Frobenius norm. The propagator is exact (no Trotter splitting), and the observed error over seeds 1–20 is at most 1.1e-14.
- Done: `test/process_tensors/t02_constructors.jl`. C2 kept. B06 fixed.

### P1: Exported functions, unit tests

**T03: Trivial process tensor and constant system Hamiltonian** *(Unit)*
- Covers: `UniformPTMPO(s_dim, Δt)`, `bond_dim`, `include_system_hamiltonian`, `evolve` with constant `h_s`.
- Setup: trivial process tensor; random Hermitian `h_s` and random ρ₀ for d = 2 and d = 3; Δt = 0.1, n = 50.
- Reference: `e^{−iHt} ρ e^{iHt}`. The symmetric splitting is exact here.
- Checks:
  - Dynamics match at all steps, both with `evolve(...; h_s)` and with `include_system_hamiltonian(pt, h_s)` evolved without `h_s` (bond dimension still 1).
  - `bond_dim == 1`, `s_dim`, `delta_t`, and `pt(path) == 1`.
  - `include_system_hamiltonian(pt, nothing) === pt`.
  - `return_full` returns the final state with shape `(1, d²)`, equal to `transpose(vec(ρ(t)))`.
  - The assertions on Δt ≤ 0 and on a wrongly sized `h_s` fire, in both `include_system_hamiltonian` and `evolve`.
- Tolerance: atol 1e-10 on the Frobenius norm. The observed error over seeds 1–20 is at most 2.4e-14.
- Done: `test/process_tensors/t03_trivial_process_tensor.jl`. No findings.

**T04: `evolve` with a time-dependent Hamiltonian converges at second order** *(Unit)*
- Covers: `evolve(...; h_s::Function)` and the basic midpoint `local_channel`.
- Setup:
  - (a) Trivial process tensor; `h(t) = (1 + cos ωt) σx` with ω = 2, which commutes with itself at all times; ρ₀ = |0⟩⟨0|; final time t = 5; Δt ∈ {0.1, 0.05, 0.025}.
  - (c) Qubit plus a damped pseudomode from `UniformPTMPO_from_GKSL` (g = 0.5, κ = Ω = 1, Nb = 4, coupling σx), so that the order of the half steps around the process tensor matters; `h_0 = 0.2σz + 0.4σy`; Δt = 0.1, n = 50.
- Reference: `U(t) = exp(−i σx (t + sin(ωt)/ω))`, analytic, for (a); `evolve` with the matrix `h_0` (T03) for (c).
- Checks:
  - (a) The maximum Frobenius error over all steps falls by a factor in [3, 5] at each halving of Δt (two ratios, which rule out a constant offset). Observed: 2.95e-4, 7.37e-5, 1.84e-5; ratios 3.9995 and 3.9999.
  - (c) `h_s = t -> h_0` gives the same states and the same `return_full` state as `h_s = h_0`.
  - (c) The assertions fire for an `h_s` that returns a scalar or a wrongly sized matrix; the positional form `evolve(pt, ρ_0, n, h)` is a `MethodError` (C8).
- Tolerance: Trotter O(Δt²), checked through the ratio; atol 1e-10 in (c), where the two routes differ only by rounding (observed 3.6e-15). No randomness.
- Done: `test/process_tensors/t04_time_dependent_hamiltonian.jl`. C8 fixed for `evolve` (B08). K13 confirmed and logged as B07 (open, docs branch). A driven qubit coupled to a pseudomode (`h(t) = σz + cos(ωt)σx`, against a fine-step GKSL reference) was probed, ratios 4.004 and 4.011, but not added: T11(d) makes the same second-order check against the exact driven dynamics, and T11(a) ties it to `evolve` with a time-dependent `h_s` (decided at T11). Neither check fixes the order of the two half steps (issue #6).

**T05: `channel` and `choi_channel`** *(Unit)*
- Covers: `channel`, `choi_channel`, with no, constant and time-dependent `h_s`.
- Setup: pseudomode process tensor from T02(b) (Nb = 6, 0.2σz + 0.4σy inside the GKSL Hamiltonian); Δt = 0.1, n = 50. Cases: (a) no `h_s`; (b) `h_s = 0.5σx`; (c) `h_s = t -> 0.5 cos(ωt) σx`, ω = 2.
- Reference: (a) the exact reduced map `ρ ↦ Tr_B[e^{𝓛kΔt}(ρ ⊗ |0⟩⟨0|)]`, built with `superoperator`, `lindbladian` and `ptrace_bath`; (b), (c) the matrix of `ρ ↦ evolve(pt, ρ, n; h_s)[k]` (validated in T02–T04), column μ from the basis matrix E_μ, which pins every entry without a random state; the CPTP properties.
- Checks, at every step:
  - `Φ_t[k]` equals the reference; `t -> 0.5σx` gives the same maps as `0.5σx`.
  - For (a)–(c), `choi_channel` equals `C = (1/d) Σ_kl |k⟩⟨l| ⊗ Φ(|k⟩⟨l|)` built from `channel` (input in the first `kron` factor); `C` is Hermitian, positive semidefinite (eigenvalues ≥ −1e-10), has trace 1, and tracing out the output gives `I/d`.
  - The assertions fire for an `h_s` that returns a scalar or a wrongly sized matrix; the positional form `channel(pt, n, h)` is a `MethodError` (C8).
- Tolerance: atol 1e-10 on the Frobenius norm: (a) has no Trotter error, (b) and (c) compare the same products in a different order, and every map is exactly CPTP. Observed at most 1.7e-14. No randomness.
- Done: `test/process_tensors/t05_channel.jl`. C8 fixed for `channel`, with the "must return a matrix" assertion of `evolve` added (B08). The `choi_channel` docstring now states the Choi convention (B09).

**T06: Process tensor algebra `^` and `*`** *(Unit)*
- Covers: `^(pt, y)`, `*(pt, Φ)`, `*(Φ, pt)`.
- Setup: pseudomode process tensor from T02(b) (Nb = 6, 0.2σz + 0.4σy inside the GKSL Hamiltonian), whose `q` is a row-and-column permutation of e^{𝓛Δt}, so `pt^y` is the same model with step yΔt; Δt = 0.1, n = 50. Two non-commuting unitary channels, U₁ = e^{−0.3iσx} and U₂ = e^{−0.5iσz}, built with `superoperator`.
- Reference: exact identities; the exact reduced maps from `test/exact_references.jl`; the dynamical maps from `channel` (validated in T05), compared as whole matrices, so no random state is needed.
- Checks:
  - (a) `channel(pt^2, n)[k]` equals `channel(pt, 2n)[2k−1]`; Δt doubles; `bond_dim`, `v_r` and `v_l` are unchanged.
  - (b) `(pt^0.5)^2` reproduces `q` and Δt; `channel(pt^0.5, 2n)` equals the exact reduced map `Tr_B[e^{𝓛kΔt/2}(· ⊗ |0⟩⟨0|)]` at every half step.
  - (c) Trivial process tensor: `channel(Φ₁ * pt * Φ₂, n)[k]` equals `(Φ₁Φ₂)^(k−1)`, so Φ₂ acts first. The test also asserts that Φ₁Φ₂ and Φ₂Φ₁ differ.
  - (d) Pseudomode process tensor: the same product equals the exact joint step `(U₁ ⊗ 1) e^{𝓛Δt}[(U₂ ⊗ 1) · (U₂ ⊗ 1)†] (U₁ ⊗ 1)†`, traced over the bath; with bond dimension 1 in (c), a mix-up of the bath and system legs would go unseen.
  - (e) The identity channel on either side changes nothing; a wrongly sized Φ gives "Channel shape inconsistent." on both sides; `pt^y` with y = 0 or −1 gives "Power y should be positive." (B10).
- Tolerance: atol 1e-10 on the Frobenius norm. (a), (c), (d), (e) are exact products (observed at most 2.5e-14). (b) goes through the Schur-based square root of the 144 × 144 matrix `q` (observed 1.1e-13 for `(pt^0.5)^2` and 6.5e-13 against the exact map). No randomness.
- Runtime: about 16 s on its own, of which about 9 s is the one-off compilation of the non-integer matrix power in `pt^0.5`.
- Done: `test/process_tensors/t06_algebra.jl`. B10 (`^` accepted y ≤ 0) and B11 (`*` docstrings) fixed. Note: Julia rewrites a literal `pt^-1` as `inv(pt)`, a `MethodError`; only a non-literal `y` reaches the assertion.

**T07: `truncate`** *(Unit)*
- Covers: `UniformTEMPO.truncate`, and `orthogonalize` through it.
- Setup: the T02(b) pseudomode process tensor (Nb = 6, bond dimension 36), Δt = 0.1, n = 50; 20 random Liouville paths of length 30 (seeded).
  - (a) `truncate(pt, 1e-14)`, below every singular value (the smallest `s_i/s_1` is about 1e-13), with `pre_svd` true and false: only the change of gauge.
  - (a′) Real cuts on the same tensor, `tol` ∈ {1e-6, 1e-8, 1e-10, 1e-12}.
  - (b) A redundant process tensor: `q` in both diagonal blocks of twice the bond dimension, zero boundary entries on the copy. Built from the bath part alone with Nb = 3 and the default `pre_svd`, where the canonical form converges (B14).
  - (c) A `uniTEMPO` process tensor of the T16 spin-boson model (tol 1e-12, bond dimension 30), truncated at `tol` ∈ {1e-3, 1e-5, 1e-7, 1e-9}; `evolve` with `h_s = 0.2σz + 0.4σy`, ρ₀ = |+⟩⟨+|, t = 10.
- Reference: the untruncated process tensor, through `channel` (T05) and `pt(path)`.
- Checks:
  - (a), (b): bond dimension ≤ the original; `channel` and `pt(path)` unchanged; in (b) the redundant tensor itself has the dynamics of the original.
  - (a′), (c): the bond dimension does not shrink as `tol` shrinks, the deviation shrinks as `tol` shrinks, and the coarsest deviation is above 1e-8.
  - After `using UniformTEMPO`, `truncate === Base.truncate` (K7).
- Tolerance: atol 1e-10 in (a), (b): canonical form iterated to 1e-14 and fixed points from an eigensolver (observed at most 3e-13; paths at most 8.3e-14 over seeds 1–20). (a′), (c) check orderings only, because the error is not of order `tol` (B13). Observed in (a′): bond dimensions 7, 11, 17, 29 and errors 1.8e-2, 1.3e-3, 7.7e-5, 1.1e-5; in (c): bond dimensions 3, 6, 9, 13 and errors 9.3e-2, 4.7e-3, 1.1e-3, 1.4e-4.
- Runtime: about 25 s on its own, mostly compilation and `uniTEMPO`.
- Done: `test/process_tensors/t07_truncate.jl`. B12 (K7 and the C4 docstring) fixed; B13 docstring fixed, open in issue #4; B14 open in issue #5. The plan's original (a), "dynamics unchanged after a cut at 1e-12", was dropped with approval (B13).

**T08: `spectrum`** *(Unit)*
- Covers: `spectrum`, including `enforce_physical`.
- Setup: Δt = 0.1. (a) Trivial process tensor (d = 3) with a random Hermitian `h_s` (seeded); the test asserts max|ΔE|·Δt < π (at most 0.38 over seeds 1–20). (b) Pseudomode process tensor from T02(b) (Nb = 6, 0.2σz + 0.4σy inside the GKSL Hamiltonian), `h_s = nothing`; the test asserts max|Im λ|·Δt < π (0.64). (c) `enforce_physical` on (b) and on a tensor with `q` scaled by 1.1 (6 of 144 modes grow).
- Reference: (a) `γ = −i(E_i − E_j)` for all pairs; (b) the eigenvalues of 𝓛 from `lindbladian`. The tensor in (b) is `exp(𝓛Δt)` up to a permutation of the basis.
- Checks:
  - (a) and (b) match their references as multisets, by nearest match in both directions (sorting could swap the members of a conjugate pair through rounding).
  - (a) `|Re γ| ≈ 0`; (b) `γ[1] ≈ 0` and `Re γ ≤ 0`. In (a) the order among undamped modes is arbitrary, so `γ[1] ≈ 0` is checked in (b) only.
  - `R · Diagonal(exp.(γt)) · R⁻¹` equals `q` at t = Δt in (a), and `q` and `q¹⁰` at t = Δt and 10Δt in (b).
  - (c) `γ[1] == 0` exactly; every other `γ` with positive real part keeps only its imaginary part, the rest are unchanged; `R` is unchanged.
- Tolerance: (a) atol 1e-12, eigenvalues of a unitary (normal) matrix (observed at most 2.7e-14 over seeds 1–20); (b) atol 1e-10, eigenvalues of the non-normal 144 × 144 `q` with cond(R) ≈ 3e3 (observed 4.7e-13; reconstruction 3.9e-12).
- Runtime: about 10 s on its own.
- Done: `test/process_tensors/t08_spectrum.jl`. B15 (docstring formula, sorting, principal logarithm, `enforce_physical`; C15 `enforce_physical::Bool`) fixed.

**T09: `steadystate`** *(Unit)*
- Covers: `steadystate` with the default Krylov solver and with `ED = true`, plus `return_full` and the keyword `h_s`.
- Setup: pseudomode process tensor from T02(b), with the system Hamiltonian inside `H` (so it is exact; its bath index is the physical bath Liouville index). The Krylov solver starts from a random vector, so the test is seeded. For `h_s`, the same model with the bath part only.
- Reference: the null vector of `𝓛` (asserted 1-dimensional), normalised to trace 1: its system state, and the joint state in the process-tensor layout of T02.
- Checks:
  - Both solvers agree with each other and with the reference; the result is Hermitian, has trace 1 and is positive semidefinite.
  - `return_full` (both solvers) equals the exact joint state, is invariant under one step of `q`, and `evolve` from it stays at ρ_ss for 20 steps.
  - `steadystate(pt_b; h_s = h)` equals `steadystate(include_system_hamiltonian(pt_b, h))`, with `ED` (atol 1e-12) and with Krylov.
- Tolerance: atol 1e-10. The Krylov residual tolerance 1e-12 divided by the gap |1 − λ₂| ≈ 0.04 of `q` gives about 3e-11; `ED` is limited by the eigenvector conditioning. Observed at most 3.2e-13 over seeds 1–20.
- Runtime: about 15 s on its own.
- Done: `test/process_tensors/t09_steadystate.jl`. No change to `src/`. C15: the uppercase keyword `ED` is kept, since `docs/src/troubleshooting.md:35` documents it. The `steadystate` docstring (normalisation and shape of `return_full`, solver choice, unique steady state) is left as it is (decided at T09).

**T10: `process_tensor` and `pt_to_choi`** *(Unit)*
- Covers: `process_tensor`, both with and without ρ₀, and `pt_to_choi`.
- Setup: pseudomode process tensor from T02(b) (0.2σz + 0.4σy inside `H`), `h_s = 0.5σz` as keyword, random ρ₀ (seeded). Interventions are unitary kicks `A = superoperator(ρ ↦ UρU†)` with U₁ = e^{−0.3iσx}, U₂ = e^{−0.5iσy}, contracted as `A[μ_O, μ_I]`; A₂ is not symmetric, so swapping μ_I and μ_O would show. Contractions are plain loops over the Liouville indices.
- Reference: `evolve(...; return_full = true)` up to the intervention, applying the intervention to the system index (`x * transpose(A)`), then continuing with `evolve`.
- Checks:
  - (a) `n = [10, 20]`: the identity intervention reproduces `evolve` at step 20.
  - (b) A kick A₂ at step 10 matches the reference; three interventions, `n = [5, 12, 20]` with A₁ and A₂, so the loop in `process_tensor` runs twice.
  - (c) The version without ρ₀, contracted with `vec(ρ₀)` on μ⁰, equals the version with ρ₀ entry by entry.
  - (d) The stationary process tensor `process_tensor(pt, x_ss, [0, 10])` from `steadystate(...; return_full = true)` (a full state as ρ₀, first step 0, as in `examples/process_tensors.jl`) stays at ρ_ss with the identity intervention.
  - (e) `pt_to_choi` gives a Hermitian, positive semidefinite, trace-1 matrix for both index layouts (with ρ₀: odd; without: even); for one step without ρ₀ it equals `choi_channel(pt, n)[end]` with the two factors swapped (C16).
  - (f) Unordered `n` and a negative `n[1]` raise assertion errors and a function `h_s` raises an `ErrorException`, in both methods (B16).
- Tolerance: atol 1e-10, floating-point rounding only (observed at most 1.3e-14 over seeds 1–20), except (d), limited by the Krylov steady state (about 3e-11, T09; observed at most 1.9e-12). The smallest Choi eigenvalue is 1.4e-5, so positivity is not near its boundary.
- Runtime: about 14 s on its own.
- Done: `test/process_tensors/t10_process_tensor.jl`. B16 (K16 and C7 for `process_tensor`: `error(…)` instead of `throw("…")`; new `n[1] ≥ 0` assertion) fixed. C16 (Choi factor order) recorded, no change.

**T11: `floquet_process_tensor`** *(Unit)*
- Covers: `floquet_process_tensor`, and `steadystate` on a Floquet tensor.
- Setup: pseudomode process tensor with the bath part only (as T09(c): coupling σx, g = 0.5, κ = Ω = 1, Nb = 6); `h(t) = σz + 0.5 cos(ωt) σx` with period T = 2 (ω = π), m = 20 steps of Δt = 0.1 per period; random ρ₀ (seeded); 10 periods.
- Reference: (a) `evolve(pt, ρ₀, k·m; h_s = h)`, sampled stroboscopically; (b), (e) the pseudomode process tensor built directly at the rescaled step, which does not go through `^`; (d) the exact one-period map of the joint generator 𝓛(t) (from `lindbladian`), a product of midpoint exponentials over N_f = 1280 fine steps, and its fixed point for the Floquet steady state.
- Checks:
  - (a) `ptf.delta_t == T`; `s_dim`, `bond_dim`, `v_r` and `v_l` unchanged; `evolve(ptf, ρ₀, k)` equals the reference for k = 0…10, and so does the `return_full` state.
  - (b) A non-commensurate period T′ = 2.03 (m′ = 20 steps of 0.1015, through `pt^1.015`): `ptf′.delta_t == T′`, and the stroboscopic states equal the reference.
  - (c) The Floquet steady state from Krylov and `ED`: the two agree; it is Hermitian, has trace 1 and is positive semidefinite; the `return_full` state returns to itself after one period of `evolve` with `h`, and ρ(kT) = ρ_ss for k ≤ 3, while the state moves by more than 0.1 within the period.
  - (d) At Δt = 0.1, 0.05, 0.025, the stroboscopic states and the Floquet steady state converge to the exact ones at second order (two ratios each in [3, 5]). The reference is asserted converged (N_f from 640 to 1280 changes it by less than 1e-5) and its fixed point unique.
  - (e) T = 0.04 < Δt/2 gives one step per period, equal to the tensor built directly at that step; T ≤ 0 and an `h_s` returning a scalar or a wrongly sized matrix raise assertion errors (B17).
- Tolerance: atol 1e-10. (a) and (e) differ by rounding only (observed at most 4.3e-14 over seeds 1–20); (b) goes through the Schur-based `q^y` (7.8e-13); (c) Krylov residual tolerance over the gap |1 − λ₂| ≈ 1.5 of the one-period map (2.5e-15). (d) checks the order: errors 5.5e-4, 1.4e-4, 3.4e-5 for the states (seed 11), ratios 3.995–4.028 over seeds 1–20; the reference error (about 1e-6) is below 4% of the smallest error compared. What (d) detects, probed: both half steps on one side of the process tensor give ratio 1.97; swapping the two half steps keeps second order (ratios 4.00, error 4× larger) and is not detected; open for discussion in issue #6.
- Runtime: about 23 s on its own, of which about 9 s is the compilation of the non-integer matrix power (shared with T06); about 5 s within the full suite.
- Done: `test/process_tensors/t11_floquet_process_tensor.jl`. B17 (T ≤ 0 accepted, T < Δt/2 failed; docstring) fixed. Settles the T04(b) question: not added. Whether the tests should also fix the order of the half steps is open in issue #6.

**T12: `uniTEMPO` path values and basis handling** *(Unit)*
- Covers: `uniTEMPO` with a single coupling operator (including the degeneracy filter and the eigenbasis rotation), the list form with one operator for (c), and `pt(path)`.
- Setup: exponential BCF from T01 (g = 0.5, κ = Ω = 1), Δt = 0.1; 20 random Liouville paths of 400 steps (seeded), longer than the memory cutoff (n_c = 128 to 256), so that the cutoff enters the comparison.
  - (a) `σz` at tol ∈ {1e-7, 1e-9, 1e-11} (bond dimensions 12, 18, 25).
  - (b) 3-level `s = diag(1, 1, −1)` (degenerate), same tolerances.
  - (c) Rotated `s′ = V s V⁻¹`, `V = exp(iH)` with a random Hermitian H, for σz and for diag(1, 1, −1), passed as `Hermitian(s′)` in the single and the list form; random `h_s` and ρ₀, n = 100.
- Reference: `exact_gaussian_influence` (validated in T01), which keeps the whole memory and is not compressed, for (a) and (b); for (b) also the exact identity that the influence functional depends only on the eigenvalues along the path (level 2 of `s` mapped onto level 1 of σz); unitary covariance for (c), `ρ′(t) = V ρ(t) V⁻¹` with `h′ = V h V⁻¹` and `ρ₀′ = V ρ₀ V⁻¹`.
- Checks:
  - (a), (b) Every path value is within 1000·tol of the reference at each tol, and the maximum error falls as tol falls.
  - (b) `bond_dim` equals that of σz, and `pt₃(path)` equals the σz tensor on the mapped path.
  - (c) The rotated dynamics equal the rotated reference at all steps, in both forms.
  - The exact hermiticity check (B18): `σz + 1e-16|1⟩⟨2|` is rejected in both forms, and accepted as `Hermitian(s)`.
- Tolerance: (a), (b) 1000·tol: the path error follows the SVD cutoff with a prefactor that tol does not fix (observed at most 134·tol over seeds 1–20, at tol = 1e-11 for the degenerate `s`; 6.6e-6, 6.4e-8, 1.3e-9 for diag(1, 1, −1) and 1.4e-6, 1.2e-8, 2.3e-10 for σz). (b) identity atol 1e-12, the same influence network (observed exactly 0). (c) atol 1e-10: the network depends only on the eigenvalues of `s`, which agree to about 1e-15, so the tensors differ by the change of basis (observed at most 3.3e-13).
- Runtime: about 26 s on its own, of which about 12 s is the compilation of `uniTEMPO`; about 5 s within the full suite.
- Done: `test/unitempo/t12_unitempo_paths.jl`. K15 confirmed and logged as B18: the exact check `s' == s` is kept (decided at T12), and the messages and the `uniTEMPO` docstring now point to `Hermitian(s)`; whether the check should be approximate is open in issue #7.

**T13: `uniTEMPO` input forms and options** *(Unit)*
- Covers: the input forms, keyword options, input checks and warnings of `uniTEMPO`.
- Setup: the T12(a) model (σz, exponential BCF of T01, Δt = 0.1, tol = 1e-9, n_c = 256, bond dimension 18); 20 random paths of 400 steps (seeded).
- Reference: the default `uniTEMPO(σz, Δt, bcf, tol)` for (a); `exact_gaussian_influence` (T01) for (b), (c).
- Checks:
  - (a) The same process tensor, path by path, for: the BCF as a precomputed η vector (`compute_η(bcf, Δt, 1000)`); the list form `[σz]` with a 1×1 matrix BCF; `auto_nc = false` with `n_c = 512`, twice the automatic cutoff; `ftype = Float64`.
  - (b) `low_rank_svd = true` with `truncation = :abs` at tol ∈ {1e-7, 1e-9, 1e-11}: within 1000·tol of the reference, and the error falls as tol falls. `svd_filtering_tol` ∈ {1e-10, 1e-12} (below tol): within 1000·tol, and the distance to the default tensor falls with the filtering tolerance.
  - (c) `cap_rank = 10` caps the bond dimension without an error and loses accuracy; `max_rank = 5` throws an `ErrorException` in both forms (B21).
  - (d) A non-Hermitian `s` raises an assertion error; `truncation = :foo` an `ArgumentError` (B21); `n_c = 8` with the automatic search the `find_nc` error; `auto_nc = false` with `n_c = 8` the "memory cutoff may be too small" warning; `s` = 0, 1 and 2·1 give the trivial process tensor with every path value 1 (B20).
- Tolerance: (a) atol 1e-12, the same operations (observed exactly 0). (b) 1000·tol, as in T12: observed at most 77·tol for `:abs` with low-rank SVD and 13·tol with SVD filtering over seeds 1–20; distances to the default 6.5e-10 to 1.9e-9 and 5e-12 to 9e-12. (c) observed: bond dimension 10, errors 1.5e-6 to 4.6e-6 against 4e-9 to 1.1e-8 for the default.
- Runtime: about 31 s on its own, mostly compilation (`uniTEMPO`, the list form, the low-rank SVD, the SVD filtering); about 6 s within the full suite.
- Not tested: `ftype` other than `Float64`, which cannot finish (K9, B19, open in issue #8; the plan's Float32 check at about 1e-4 is dropped until the issue is settled). Probed with a scratch fix: Float32 path values agree to about 6e-4 over 400 steps.
- Done: `test/unitempo/t13_unitempo_options.jl`. B19 (K9) open in issue #8; B20 (K10), B21 (K16, K17) and B22 (C4, C5, `svd_filtering_tol` below `tol`) fixed.

**T14: `uniTEMPO` with commuting coupling operators** *(Unit)*
- Covers: the multi-operator `uniTEMPO` on its commuting branch, and its check of the input sizes.
- Setup: α₁(τ) = 0.25 e^{−|τ|−iτ} (T01), α₂(τ) = 0.09 e^{−2|τ|+0.5iτ}, Δt = 0.1, 20 random paths of 400 steps per case.
  - (a) `[σz, σz]` with BCF matrix `diag(α₁, α₂)`.
  - (b) `[σz, σz]` with `α₁·[1 1; 1 1]`.
  - (c) Two qubits, `[σz⊗1, 1⊗σz]` with `diag(α₁, α₂)`: independent baths.
  - (d) Two qubits, `[σz⊗1, 1⊗σz]` with `α₁·[1 c; c 1]`, c = 0.6: correlated baths.
  - (e) The number of operators does not match the BCF size, as a function (with and without `auto_nc`) and as precomputed η; operators of different sizes.
- Reference: `exact_gaussian_influence` (T01) through exact identities: (a) σz with α₁ + α₂; (b) σz with 4α₁; (c) the product of the influences of σz⊗1 with α₁ and 1⊗σz with α₂; (d) the product of the influences of σz⊗1 + c·1⊗σz and √(1 − c²)·1⊗σz, both with α₁ (the decomposition [1 c; c 1] = v vᵀ + w wᵀ).
- Checks: path values agree for tol = 1e-7, 1e-9, 1e-11 ((d) without 1e-11: bond dimension 267, about 25 s), and the error falls as tol falls; (e) raises the size assertion before `find_nc` (B23).
- Tolerance: 1000·tol per path, as in T12.
- Note (2026-12-08): with the old η₁ (B03), (a) and (b) stopped at 1.7e-5 and 5e-6 for every tol, because the cubature error of η₁ depended on how the BCF is split. B03 was fixed before T14.
- Not covered: asymmetric cross-correlations (α₁₂ ≠ α₂₁); every BCF matrix here is symmetric, so a transposed matrix would go unnoticed. T22 covers them on the non-commuting branch.

### P1: Exported functions, physics benchmarks

**T15: Pure dephasing against analytic decoherence** *(Benchmark; done: `test/physics_benchmarks/t15_pure_dephasing.jl`)*
- Covers: the `uniTEMPO` → `evolve` pipeline, including the automatic memory cutoff for a power-law BCF.
- Setup: `s = σz`, `h_s = nothing`, `ρ₀ = |+⟩⟨+|`.
  - (a) Exponential BCF (T01 parameters), Δt = 0.1, N = 1000 steps (t ≤ 100, beyond n_c = 128–256), tol = 1e-7, 1e-9, 1e-11.
  - (b) Zero-temperature Ohmic BCF with a = 0.1, ω_c = 1, **Δt = 0.4** (changed from 0.1, F2/K19), t ≤ 10 (25 steps), tol = 1e-7, 1e-9.
- Reference: `exp(−4 Re Φ(t))` for (a) and `(1 + ω_c²t²)^(−2a)` for (b).
- Checks: coherence error ≤ C·tol at all steps, with C = 1e4 (a; observed 690–4500·tol, error ~ tol^0.8) and 1e3 (b; observed 170–270·tol); the error falls at least tenfold per hundredfold decrease of tol; |ρ₁₁ − ρ₂₂| ≤ 1e-12·n (observed ≤ 8e-14 per step); |tr ρ(n) − 1| ≤ 100·n·tol (K20, issue #9); |ρ₁₂ − conj(ρ₂₁)| ≤ 1e-8 (not set by tol, see K20; observed up to 2.7e-9 at bond 510; the bound was n·tol in the first commit and was changed in T16 after the mechanism turned out wrong).
- Tolerance: no Trotter error in this setup; the SVD `tol` sets the error, with a prefactor taken from observation. The plan's "SVD tol only" was not achievable at Δt = 0.1 for (b): 3e-3 at tol = 1e-7 (F2, recorded in K19, issue #3).
- Runtime: about 5 s in the suite, 23 s standalone.

**T16: Spin-boson model with a Lorentzian bath against the exact pseudomode solution** *(Benchmark; mirrors `examples/spin_boson.jl`; done: `test/physics_benchmarks/t16_spin_boson_lorentzian.jl`)*
- Covers: `uniTEMPO` and `evolve` with a non-commuting `h_s`.
- Setup: `s = σx`, g = 0.5, κ = 1, Ω = 1, `h_s = 0.2σz + 0.4σy`, `ρ₀ = |+⟩⟨+|`, t ≤ 10, **`tol = 1e-13`** (changed from 1e-12: at 1e-12 the compression sets the Richardson residual, 7.7e-6 instead of 9.7e-7; same cost, bond 33/26), Δt ∈ {0.1, 0.05}. At `tol = 1e-10` the Δt = 0.05 error already contains compression error and the ratio is 2.8 (K19). Δt = 0.025 is left out: the error rises again there (1.9e-4 at tol 1e-12, K19).
- Reference: pseudomode exact dynamics, built with `exact_references.jl` (`annihilation`, `lindbladian`, `ptrace_bath`) and `exp(𝓛δ)`, not with `UniformPTMPO_from_GKSL`; N_b = 12 (differs from N_b = 16 by 1.4e-14). Cited: Garraway PRA 55, 2290 (1997); Tamascelli et al. PRL 120, 030402 (2018).
- Checks: (a) maximum Bloch-vector error over t ≤ 10 ≤ 0.1·Δt² (observed 0.0614·Δt²); (b) error ratio in [3.9, 4.1] (observed 4.001; tightened from [3, 5]); (c) Richardson residual (4r(Δt/2) − r(Δt))/3 ≤ e(Δt/2)/10 (observed 1/159); (d) |tr ρ(n) − 1| ≤ 1e3·n·tol (K20; observed 91 and 126·tol per step); (e) eigenvalues of ρ(n) ≥ −1e-10 (observed ≥ 3e-7 for t > 0).
- Tolerance: Trotter O(Δt²).
- Runtime: about 2 s in the suite, 21 s standalone.

**T17: Steady state against the exact pseudomode steady state** *(Benchmark; done: `test/physics_benchmarks/t17_steadystate_pseudomode.jl`)*
- Covers: `steadystate` on a `uniTEMPO` process tensor with `h_s`, default Krylov solver (seeded) and `ED = true`.
- Setup: the T16 model, tol = 1e-13, Δt ∈ {0.1, 0.05} (Δt = 0.025 left out: ratio 5.1 at tol 1e-13, 0.39 at 1e-12, K19).
- Reference: the null vector of `𝓛` (N_b = 12; null space asserted 1-dimensional, null singular value 9e-16, next 0.17), reduced to the system; differs from N_b = 16 by 1e-14.
- Checks: (a) Bloch error ≤ 0.05·Δt² (observed 0.0232·Δt²); (b) ratio in [3.9, 4.1] (observed 4.004; tightened from [3, 5]); (c) Richardson residual ≤ e(Δt/2)/100 (observed 1/763); (d) Hermitian to 1e-8 (K20; observed ≤ 2e-9) and positive (smallest eigenvalue 0.228); (e) Krylov and `ED` agree to 1e-8 (at most 6.4e-10 over seeds 1–20); (f) `evolve` from |+⟩⟨+| to t = 80, divided by its trace (K20), within 1e-8 of `steadystate` at the same Δt (the difference is the Krylov error). Passes for seeds 1–20.
- Tolerance: Trotter O(Δt²).
- Runtime: about 1 s in the suite, 22 s standalone.

> **T18–T20, T23 and T25 wait for decision D5** (notation of the multi-time correlation functions, and possibly a general multi-time correlation function). Their setup and checks below may change once D5 is settled.

**T18: Two-time correlations against the quantum regression theorem** *(Benchmark; done: `test/physics_benchmarks/t18_two_time_correlations.jl`)*
- Covers: `two_point_correlations` in its transient and stationary forms, with constant and time-dependent `h_s`, and with an operator given as a superoperator.
- Setup: the T16 model (tol 1e-13, Δt ∈ {0.1, 0.05}); `o₁ = σx` at s = 2, `o₂ = σz`, t ≤ 10; a right-acting `o₁ = σ⁻` as a superoperator (with a Hermitian `o₁` the right-acting result is the complex conjugate of the left-acting one); `h_s(t) = h_s + 0.3 sin(1.5t) σz`.
- Reference: the exact two-time formula in section 3 on the pseudomode (N_b = 12, 1.6e-14 from N_b = 14), transient and stationary; for the time-dependent `h_s`, RK4 on the joint Lindblad equation at step 1e-3 (5.5e-13 from step 2e-3).
- Checks:
  - (a)–(d) error ≤ 0.1·Δt² (observed 0.044, 0.032, 0.043, 0.055·Δt²), Δt ratio in [3.9, 4.1] (observed 3.992–4.002; tightened from [3, 5] as in T16).
  - (e) The function form of `h_s` gives the constant form to 1e-12 (observed 9e-15).
- Tolerance: Trotter O(Δt²).
- Runtime: about 40 s standalone.

**T19: Two-point Fourier correlations and susceptibility against the exact resolvent** *(Benchmark; done: `test/physics_benchmarks/t19_fourier_correlations.jl`)*
- Covers: `two_point_correlations_fourier` in its stationary and transient forms, and `susceptibility`.
- Setup: the T16 model (tol 1e-13, Δt ∈ {0.1, 0.05}); `o₁ = σx`, `o₂ = σz` for C(ω), `o₁ = o₂ = σx` for χ(ω); 50 frequencies in [−5, 5] (0 not on the grid, smallest |ω| = 0.10).
- Reference: the formulas for `C(ω)` and `χ(ω)` in section 3 (N_b = 12, 6e-14 from N_b = 14).
- Checks: error ≤ 0.4·Δt² (observed 0.207, 0.116, 0.210·Δt², max |C| ≈ 2.5), Δt ratio in [3.9, 4.1] (observed 3.995–4.004; tightened from [3, 5] as in T16).
- Tolerance: Trotter O(Δt²); the package's generator `log(q)/Δt` differs from `𝓛` at that order.
- Runtime: about 23 s standalone.

**T20: Three- and four-point Fourier correlations against the exact resolvent** *(Benchmark; mirrors `examples/multi_time_correlations_fourier.jl`; done: `test/physics_benchmarks/t20_multi_time_fourier.jl`; B33 and B34 fixed)*
- Covers: `three_point_correlations_fourier` and `four_point_correlations_fourier`, transient and stationary.
- Setup: the T16 model (tol 1e-13, Δt ∈ {0.1, 0.05}); `o₁ = σx` and `o₃ = σz` from the right (superoperators), `o₂ = σ⁻` and `o₄ = σx` from the left (plain operators, D5); two different grids of 20 points, `ω₁₂ ∈ [−4, 4]` and `ω₂₃`/`ω₃₄ ∈ [−3.1, 2.9]`, neither containing 0; waiting times t₂₃ ∈ {0, 2}.
- Reference: the multi-time formula in section 3 (resolvent per transformed interval, `e^{𝓛t₂₃}` for the waiting time); the three-point function is the special case `O₃ = I`, t₂₃ = 0.
- Checks:
  - Agreement with the reference, error ≤ 1.0·Δt² (observed 0.29–0.57·Δt², max |R| ≈ 3.7), Δt ratio in [3.9, 4.1] (observed 3.984–4.008). The transposed result is off by O(1), so this pins down the axis order (rows ω₂₃/ω₃₄, columns ω₁₂).
  - Plain operators equal their left-acting superoperators (transient form; the stationary one starts `steadystate` from a random Krylov vector, 4e-10 between calls).
  - B33: the default `h_s = nothing` works (it threw a `MethodError`). B34: grids of different lengths work (they were rejected because of a transposed allocation).
- Tolerance: Trotter O(Δt²).
- Runtime: about 25 s standalone.

**T21: Two independent baths** *(Benchmark; mirrors docs "Combining two environments"; done: `test/physics_benchmarks/t21_two_independent_baths.jl`)*
- Covers: `+` (the ACE combination), `truncate` of the combined tensor, multi-operator `uniTEMPO` with non-commuting operators, and the time steps accepted by `+`.
- Setup: system coupled through `σx` to bath 1 and through `σz` to bath 2, each with `α(t) = 0.2 exp(−|t| − it)`; `h_s = 0.2σz + 0.4σy`; `ρ₀ = |+⟩⟨+|`; t ≤ 10; tol = 1e-12; Δt ∈ {0.1, 0.05}.
- Reference: two-mode pseudomode exact dynamics, propagated in matrix form with `gksl_propagate` (added to `exact_references.jl`; equal to `exp(δ𝓛)` of `lindbladian` to 2e-14). **N_b = 10 per mode**, not the plan's 4: N_b = 4 → 5 changes the Bloch vector by 1.2e-3, 9 → 10 by 1.6e-10.
- Checks:
  - (a) `pt1 + pt2`: bond dimension is the product; error ≤ 0.1·Δt² (observed 0.0626·Δt²); ratio in [3.9, 4.1] (observed 4.004); Richardson residual ≤ e(Δt/2)/10 (observed 1/58).
  - (b) `uniTEMPO([σx, σz], Δt, diag(α, α), tol)`: error ≤ 0.1·Δt² (observed 0.0625–0.0626·Δt²); ratio in [3.9, 4.1] (observed 4.006; 3.762 at tol 1e-10). No Richardson check: the remainder is 1/5 of e(Δt/2) at tol 1e-12 (compression at the internal half step).
  - (c) `truncate` on the docs example (tol 1e-8, Δt = 0.05, bond 100): bond falls (12 and 25), change ≤ 100·√tol (observed 23 and 54·√tol for cuts at 1e-6 and 1e-8; 23–138·√tol over cuts 1e-5 to 1e-13, not monotone), and it shrinks from 1e-6 to 1e-8. The plan's "within the truncation tolerance" does not hold: see B13 (update in T21).
  - (d) `+` with steps 0.05 and 0.075 throws "time steps should be equal"; with 0.05 and 0.1 the result has `delta_t = 0.1` in both orders and matches the reference (6.3e-4 ≤ 0.1·Δt²). Was `@test_broken` until the fix of B24 (issue #10).
- Tolerance: Trotter O(Δt²).
- Runtime: 83 s standalone, about 51 s in the suite (mostly the two multi-operator builds at tol 1e-12, ~33 s). Kept; listed in §10 for the final pass.

**T22: Jaynes–Cummings model with a thermal mode** *(Benchmark; mirrors `examples/jaynes_cummings.jl`; done: `test/physics_benchmarks/t22_jaynes_cummings_thermal.jl`)*
- Covers: multi-operator `uniTEMPO` with correlated, non-commuting coupling operators and a matrix-valued BCF.
- Setup:
  - γ = 2, Ω = 2, g = 1, n̄ = 0.25, `h_s = 0.5σx`, `ρ₀ = |+⟩⟨+|`, t ≤ 5, tol = 1e-12, Δt ∈ {0.1, 0.05}.
  - BCF matrix, with `s₁ = σx` and `s₂ = σy`:

        α₀(t) = g²(1+n̄) e^{−γ|t|−iΩt} + g² n̄ e^{−γ|t|+iΩt}
        α₁(t) = g²(1+n̄) e^{−γ|t|−iΩt} − g² n̄ e^{−γ|t|+iΩt}
        α(t)  = [α₀ −iα₁; iα₁ α₀] / 4

- Reference:
  - Exact model `H = g(σ₋⊗a† + σ₊⊗a) + Ω a†a + h_s`.
  - Jump operators `L₁ = √(2γ(1+n̄)) a` and `L₂ = √(2γn̄) a†`.
  - Mode initially thermal with mean occupation n̄. Checked: N_b = 20 (differs from N_b = 25 by 1.4e-12; N_b = 15 by 3e-9, N_b = 10 by 4e-6).
- Checks: (a) maximum Bloch-vector error ≤ 0.1·Δt² (observed 0.0678 and 0.0698·Δt²); (b) Δt ratio in [3.7, 4.3] (observed 3.885, stable for tol 1e-11 to 1e-13: a Δt⁴ term of about −0.27·Δt⁴ lowers it); (c) Richardson residual ≤ e(Δt/2)/10 (observed 1/21); (d) |tr ρ(n) − 1| ≤ 1e3·n·tol (K20; observed 4 and 7·tol per step); (e) eigenvalues ≥ −1e-10 (observed ≥ 9e-4 for t > 0).
- Tolerance: Trotter O(Δt²).
- Runtime: 34 s standalone; a few seconds in the suite.

**T23: Fluctuation–dissipation theorem for a thermal Ohmic bath** *(Benchmark; mirrors `examples/spin_boson_fdt.jl`; done: `test/physics_benchmarks/t23_fdt_ohmic.jl`; B35 open)*
- Covers: `susceptibility` and `two_point_correlations_fourier` in thermal equilibrium.
- Setup:
  - `s = σx`, `h_s = σz`, β = 1, tol = 1e-9, Δt ∈ {0.1, 0.05}.
  - Ohmic BCF of the example (a = 0.2, ω_c = 5):

        α(t) = (a/π)Γ(s+1)(ω_c/(1+iω_c t))^{s+1} + (2a/(πβ^{s+1}))Γ(s+1) Re ζ(s+1, (1+βω_c+iω_c t)/(βω_c))

  - Frequencies 0.5 ≤ |ω| ≤ 5 (38 points). Near ω = 0 the steady-state pole and the divergence of n_B amplify the rounding of the eigendecomposition (condition number of the eigenvectors ~1e11 at tol 1e-9, up to 5e12 at 1e-11); with |ω| ≥ 0.1 the deviation is 8.6e-5 at Δt = 0.1, and at tol 1e-11 it rises to 1e-3 there (leading rate +3e-11, #9).
- Reference: the exact relation `2 Re C(ω) = 2(n_B(ω) + 1) Im χ(ω)`, with `n_B = 1/(e^{βω} − 1)`, in the package's `e^{+iωt}` convention, and detailed balance `S(−ω) = e^{−βω} S(ω)` with `S = 2 Re C`; both derived in a comment of the test. The example evaluates at −ω, where the two sides differ by ~5: B35 (open, docs branch).
- Checks: both relations hold to 1e-4 (observed FDT 3.3e-5 and 9.0e-6, KMS 1.7e-5 and 7.7e-6, max S ≈ 4.6); max S ≥ 1; the FDT deviation at Δt = 0.05 is at most half that at 0.1 (observed 1/3.7). The deviation does not scale cleanly as Δt² (Trotter and compression mix; at Δt = 0.2 it is 5e-3, with ω_cΔt = 1).
- Tolerance: Trotter O(Δt²) and the SVD `tol`, bounds from the observed values.
- Needs `SpecialFunctions` as a test dependency (decision D2).
- Runtime: about 25 s standalone.

### P2: Internal functions with user relevance

**T24: `triangular_combine` and `combine_no_trotter`** *(Benchmark; done: `test/physics_benchmarks/t24_combine_variants.jl`; B25 and B27 open, B26 fixed)*
- Covers: `UniformTEMPO.triangular_combine` and `UniformTEMPO.combine_no_trotter` (marked `#TODO: test this function`, K4), and their time-step checks (K18).
- Setup and reference: the two-bath model of T21 (σx and σz baths, α(t) = 0.2 exp(−|t| − it), `h_s = 0.2σz + 0.4σy`, ρ₀ = |+⟩⟨+|, t ≤ 10), against the two-pseudomode dynamics (`gksl_propagate`, N_b = 10).
- Checks:
  - (a) `triangular_combine` on `uniTEMPO` tensors at tol 1e-12, Δt ∈ {0.1, 0.05}, with the half-step splitting of `+`: at cut 0 it has the bond dimension of `+` and its dynamics to 1e-8 (observed 7e-12, 4e-10); at cuts 1e-8, 1e-10 and 1e-12 the bond dimension falls, the change against `+` is ≤ 1000·√cut (observed 6.6–230·√cut) and shrinks with the cut, and at 1e-12 the error against the exact dynamics is ≤ 0.1·Δt². On the docs example (bond dimension 100), the change is ≤ 3 times that of `truncate(pt1 + pt2, cut)` (observed 1.14 and 1.78 at cuts 1e-6 and 1e-8). Not on the χ = 676 tensor: `truncate` takes hours there (B27).
  - (b) `combine_no_trotter` on two pseudomode tensors (`UniformPTMPO_from_GKSL`, N_b = 3, `h_s` in the first) reproduces the two-mode dynamics at the same N_b to 1e-12 at Δt = 0.2 and 0.1, where `+` is off by ≥ 0.01·Δt² (observed 0.031·Δt²); on `uniTEMPO` tensors (tol 1e-8, Δt = 0.1, χ = 14) with `h_s` in `evolve`, error ≤ 0.1·Δt². `@test_broken` until B25 is fixed (observed 5e-14 and 1.4e-13, and 0.063·Δt², with the corrected function). The `uniTEMPO` case stays at χ·s_dim² ≤ 64 because of B28 (Julia's matrix `log`).
  - (c) A step changed with `^` (0.1·3 = 0.30000000000000004 against 0.3): `+` and `triangular_combine` accept it (B26 fixed in T24: `≈` instead of `==`); `combine_no_trotter` `@test_broken` (B25). Different steps are rejected by both with the message of `+`.
- Tolerance: Trotter O(Δt²); rounding for the exact cases.
- Runtime: about 52 s standalone, about 15 s more in the full suite (443 pass, 4 broken, ~171 s).

**T25: `two_point_correlations_fourier_schur`** *(Unit; done: `test/process_tensors/t25_fourier_schur.jl`)*
- Covers: `UniformTEMPO.two_point_correlations_fourier_schur`.
- Setup: the T19 model at Δt = 0.1, 50 frequencies in [−5, 5] (both signs, B32); as ρ₀ the full steady state from `steadystate(...; return_full = true)` (the function has no stationary form) and a system state. (a) The exact pseudomode tensor `UniformPTMPO_from_GKSL` with N_b = 3 (χ·s_dim² = 36). (b) `uniTEMPO` at tol 1e-8 with `h_s` passed (χ·s_dim² = 60, asserted ≤ 64 for B28).
- Reference: the exact resolvent of the same pseudomode (N_b = 3 for (a), N_b = 12 for (b)), and `two_point_correlations_fourier`.
- Checks: (a) agreement with the exact resolvent and the diagonalisation version, rtol 1e-10 (observed 7e-13: log(q)/Δt is 𝓛 itself); (b) agreement with the diagonalisation version, rtol 1e-10 (observed 2e-12), and with the exact resolvent within the Trotter bound of T19, 0.4·Δt² (observed 0.204 and 0.135·Δt²). Only Δt = 0.1 in (b): at 0.05 and tol 1e-8 the compression error dominates (K19), and a tighter tol takes χ·s_dim² above 64 (B28).
- Tolerance: floating point against the diagonalisation version and the exact pseudomode tensor; Trotter O(Δt²) against the exact resolvent.
- Runtime: about 30 s standalone.

### P3: Extensions

**T26: ITensors export** *(Unit; mirrors `examples/itensors_export.jl`; done: `test/extensions/t26_itensors_export.jl`)*
- Covers: `to_ITensor` and `UniformPTMPOITensor` (K14).
- Setup: the T12(a) process tensor (σz, α(t) = 0.25 exp(−|t| − it), Δt = 0.1, tol 1e-7); tags `["dephasing"]`; seeded random ρ₀.
- Reference: `evolve`, and the fields of the `UniformPTMPO`.
- Checks:
  - (a) After `using ITensors`, `UniformPTMPOITensor` is defined and exported; `to_ITensor` returns it with `s_dim` and `delta_t`. B29 (issue #13): the type should be defined in `UniformTEMPO` itself, `@test_broken`.
  - (b) Index dimensions, tags and prime levels of `q` (aux′, sys′, aux, sys), `v_l`, `v_r` and `cmb`; the entries of `q`, `v_l`, `v_r` equal those of the `UniformPTMPO`; `cmb` maps μ = i + (j − 1)s to (i, j).
  - (c) Five steps of contraction, in Liouville and in Hilbert-space form (`q * cmb * cmb'`, B30), reproduce `evolve`.
- Tolerance: floating point, atol 1e-12 (observed 3e-16).
- Running: ITensors is a weak dependency, installed only by the test target. The file runs under `Pkg.test()`, or on its own in an environment that has ITensors; `test/runtests.jl` skips it with a note when ITensors cannot be loaded (D3, decided at T26).
- Runtime: about 31 s standalone (loading ITensors).

**T27: OrdinaryDiffEq backend for `local_channel`** *(Unit; done: `test/extensions/t27_ode_backend.jl`)*
- Covers: the `LocalChannelODE` backend (K2, K12).
- Setup: trivial process tensor; a qubit driven by a rotating field, `h(t) = (ω0/2)σz + (Ω/2)(cos(ωt)σx + sin(ωt)σy)` with ω0 = 2, Ω = 1, ω = 1.5 (non-commuting at different times); seeded random ρ₀; t = 5, Δt ∈ {0.2, 0.1, 0.05}. (Changed before writing from `σz + cos(2t)σx` with a fine-step reference, which has no closed form.)
- Reference: closed form in the rotating frame, `U(t) = exp(−iωtσz/2) exp(−i[(ω0 − ω)σz + Ωσx]t/2)` (agrees with a fine midpoint product to 3e-9); for one channel with a constant H, `conj(W) ⊗ W` with `W = exp(−iHΔt)`.
- Checks:
  - (a) Loading OrdinaryDiffEq switches `local_channel_default_backend` from `LocalChannelBasic` to `LocalChannelODE`.
  - (b) One ODE channel with a constant H equals `conj(W) ⊗ W`.
  - (c) `evolve` with the ODE backend matches the closed form at every step; the basic backend shows second order, error ratio 3.8–4.2 per halving of Δt.
  - (d) The backend found before loading is restored in a `finally`, and is `LocalChannelBasic` afterwards.
- Tolerance: Tsit5 default abstol 1e-6 for (b) and (c) (observed 3e-8 and ≤ 1.3e-9 over 2000 random ρ₀); ratio band from the O(Δt²) relative correction (observed 3.986–4.003 over 2000 random ρ₀).
- Running: like T26, under `Pkg.test()`, or on its own in an environment with OrdinaryDiffEq; `test/runtests.jl` skips it with a note otherwise. Runs last in the suite and restores the backend at its end (decision D3).
- Runtime: about 11 s standalone (7 s in the testset).

### Pre-existing checks, moved

**T28: `degeneracy_filter` and `check_commuting`** *(Unit; done: `test/unitempo/t28_unitempo_helpers.jl`)*
- The assertions of the pre-existing `test_unitempo.jl` (as of b76a018) for these two helpers, unchanged, in a testset with its seed (1234, as before). Its path and option checks are retired (superseded by T12, T13).
- Checks: `transpose(s_red) * filter` rebuilds the values (atol 1e-8; observed exact over seeds 1–200) with ≤ 199 unique values after one forced degeneracy; `check_commuting` on perturbations below and above its default tolerance 100·eps(ftype), Float32 and Float64.

**T29: `left_orthogonalize`, `right_orthogonalize` and `fixed_points`** *(Unit; done: `test/process_tensors/t29_uniform_mps_helpers.jl`)*
- The assertions of the pre-existing `test_uniform_MPS.jl` (as of b76a018), unchanged, in a testset seeded with 29 (the original was unseeded).
- Checks: the gauge relations of both orthogonalisations on a random tensor (atol 1e-12, from the QR iteration tolerance 1e-14; observed at most 1.3e-14 over seeds 1–200); the fixed points are normalised against each other.

## 5. Coverage map of exported functions

| Function | Tests |
|---|---|
| `UniformPTMPO` (constructors, `pt(path)`) | T03, T12 |
| `bond_dim` | T02, T03, T07 |
| `include_system_hamiltonian` | T03 |
| `+`, `*`, `^` | T21; T06; T06 |
| `uniTEMPO` | T12–T16, T21, T22 |
| `evolve` | T02–T04, T15, T16 |
| `channel`, `choi_channel` | T05 |
| `steadystate` | T09, T11, T17 |
| `spectrum` | T08 |
| `two_point_correlations` | T18 |
| `two_point_correlations_fourier` | T19, T23, T25 |
| `susceptibility` | T19, T23 |
| `three_point_correlations_fourier`, `four_point_correlations_fourier` | T20 |
| `process_tensor`, `pt_to_choi` | T10 |
| `floquet_process_tensor` | T11 |
| `truncate` | T07, T21 |
| `to_ITensor` | T26 |

## 6. Examples turned into tests

| Example | Test | Change |
|---|---|---|
| `spin_boson.jl` | T16 (model reused in T17–T20) | plotted comparison becomes assertions; reference in plain linear algebra instead of `UniformPTMPO_from_GKSL` |
| `jaynes_cummings.jl` | T22 | same as above |
| `spin_boson_fdt.jl` | T23 | relation asserted instead of plotted |
| `multi_time_correlations_fourier.jl` | T20 | compared against the exact resolvent |
| `process_tensors.jl` | T10 | Choi validity asserted |
| `floquet_dynamics.jl` | T11 | stroboscopic identity asserted |
| `itensors_export.jl` | T26 | final `≈` turned into a test |
| `quantum_brownian_motion.jl` | T13 | option variants compared against the default |

The examples' own pseudomode comparisons go through `UniformPTMPO_from_GKSL` and `evolve`, so an error shared by both sides would cancel. The tests compute the reference independently.

## 7. Not covered by this preliminary suite

- The remaining examples:
  - `cubic_lattice_emitters.jl` (a paper figure, expensive);
  - `spin_boson_shiba.jl` (a low-frequency relation that needs long memory);
  - `spin_boson_ohmic_quench.jl` (strong coupling, no exact reference).
- Systematic convergence studies (bond dimension against `tol`, memory cutoff against BCF decay).
- Exhaustive input validation and element types beyond Float64, ComplexF64 and the Float32 check in T13.
- Internal helpers (`new_rank`, `trunc_svd`, `degeneracy_filter`, `check_commuting`, `find_nc`, `mixed_canonical`, `fixed_points`) beyond the pre-existing checks (now T28, T29) and their indirect use.
- Performance regression tests.

## 8. Code scan: issues set aside

Full scan of `src/`, `ext/`, `test/` and `Project.toml` on 2026-12-07, at commit `c46d148`. Items marked *confirmed* were reproduced with a probe script in the scratchpad; the rest come from reading the code. Nothing has been changed yet.

### 8.1 Behaviour bugs

| # | Issue | Where | Proposed fix | Reached in |
|---|---|---|---|---|
| K1 | *Confirmed.* `four_point_correlations_fourier` asserts `size(h_s)`, but `h_s` defaults to `nothing`. Calls without `h_s` fail with `MethodError`, including `three_point_…`, which delegates to it. | `uniform_process_tensors.jl:774` | Check the shape only when `h_s` is given. | T20 |
| K7 | *Confirmed.* The exported `truncate` clashes with `Base.truncate`: after `using UniformTEMPO`, `truncate` is an `UndefVarError` in user code, and `Base.truncate` is hidden as well. | `UniformTEMPO.jl:21` | Add a method to `Base.truncate` (works unqualified; `UniformTEMPO.truncate` keeps working), or stop exporting it. **Decided (T07):** no longer exported (B12). | T07 (done) |
| K8 | *Confirmed; B24, fixed after T21 (issue #10 closed); checked in T21(d).* `+` with time steps Δt and 2Δt returns `delta_t = Δt`, while the combined propagator spans 2Δt (probe: 0.1 + 0.2 gives 0.1). `include_system_hamiltonian` and `evolve` then use the wrong step. | `uniform_process_tensors.jl:122` | Return `b.delta_t` in the 2Δt branch. | T21 |
| K9 | *Confirmed.* `uniTEMPO(...; ftype = Float32)` cannot finish: `get_boundaries_uniTEMPO` dispatches to `EigsolveGeneric()`, which has no method. | `unitempo_base.jl:177`, `UniformTEMPO.jl:18` | Add the missing method, using KrylovKit, which works for any number type. | T13 (open: B19, issue #8) |
| K10 | *Confirmed.* `degeneracy_filter` throws `InexactError` when all values are zero, so `uniTEMPO` crashes for a coupling operator proportional to the identity, or zero. | `unitempo_base.jl:151` | Handle the all-zero input explicitly. | T13 (done: B20) |

### 8.2 Suspected; to probe in the listed test

| # | Issue | Where | Reached in |
|---|---|---|---|
| K2 | Loading OrdinaryDiffEq switches the global `local_channel` backend for the whole session, so test order matters. This is intended, per `docs/src/troubleshooting.md`, but it is a hazard for the test suite. | `ext/UniTEMPOOrdinaryDiffEqExt.jl:20` | T27 (D3) |
| K4 | *Confirmed broken: B25 (open, issue #12, fix proposed); T24(b) `@test_broken`.* `combine_no_trotter` is marked as untested. | `uniform_process_tensors.jl:132` | T24 |
| K5 | `Pkg.test()` fails: `Project.toml` declares no test dependencies. Confirmed; fixed in T01 (B04). | `Project.toml` | T01 (D2) |
| K6 | `examples/spin_boson_fdt.jl` evaluates the FDT at −ω; the convention derived in T23 suggests +ω. | example | T23 |
| K11 | `compute_η` uses an absolute `hcubature` tolerance of 1e-7, while η scales with Δt². Confirmed in T01 for the diagonal tile η₁ only (relative error 2.4e-3 at Δt = 0.01); the square tiles are accurate to about 1e-14. Issue #3 (B03); fixed on 2026-12-08 (η₁ as a 1D integral, reltol 1e-10), the issue stays open for review. | `unitempo_base.jl:36–37` | T01 |
| K12 | *Not confirmed in T27: the ODE backend beats the midpoint rule by orders of magnitude at every drive tried (1e-9 against 2e-3 at Δt = 0.2, ω = 1.5; 1.7e-5 against 1.0 at ω = 60). Its error grows with the drive frequency because the tolerances stay at the Tsit5 defaults, which users cannot set; no bug.* The ODE backend uses the `Tsit5` default tolerances (reltol 1e-3), which may be less accurate than the midpoint rule it replaces. | `ext/UniTEMPOOrdinaryDiffEqExt.jl:15` | T27 |
| K13 | `docs/src/troubleshooting.md` says the Trotter error is linear without OrdinaryDiffEq; the midpoint rule in `local_channel` should give second order. Confirmed in T04 for the bath-free case (ratio 4.00), which also contradicts `troubleshooting.md:5` ("quadratic"). Logged as B07, open: fixed on the docs branch (8.6). | `docs/src/troubleshooting.md:29` | T04 |
| K14 | *Confirmed: B29 (open, issue #13), T26(a) `@test_broken`; no warning when ITensors is loaded in a script, but precompiling a package that uses both fails to load the extension.* The ITensors extension `@eval`s a constant and an export into `UniformTEMPO` from its `__init__`; check for warnings and precompilation problems. | `ext/UniTEMPOITensorsExt.jl:36–41` | T26 |
| K15 | Hermiticity is checked with exact equality `s' == s`, so a numerically Hermitian matrix such as `exp(iH) s exp(−iH)` is rejected. Confirmed in T12 and logged as B18: the exact check is kept and `Hermitian(s)` is documented; the criterion is open in issue #7. | `unitempo_base.jl:300, 409, 596` | T12 (done) |
| K19 | *Known behaviour (maintainers), not a bug.* Below some Trotter step, the `uniTEMPO` error stops falling and rises again: at a fixed `tol` the compression gets less accurate as Δt shrinks. The cause is not established; the per-step influence scales as Δt², and finite precision is one candidate. Pure dephasing (T16 bath, η₁ exact, no Trotter error, t ≤ 10): the maximum trace distance is 2e-7, 5e-9 and 2e-10 at Δt = 0.1, but 5e-3, 1e-3 and 4e-4 at Δt = 0.0025, for tol = 1e-10, 1e-12 and 1e-14. With `h_s` (the T16 model, tol 1e-14), the error falls as Δt² down to Δt ≈ 0.02 and rises below that. Shown in issue #3. Much stronger for the zero-temperature Ohmic bath of T15(b) (F2, T15 probe; a = 0.1, ω_c = 1, pure dephasing, max coherence error for t ≤ 10, automatic n_c): at tol = 1e-7 the error is 2.7e-5, 5.2e-4, 3.0e-3, 6.0e-3, 3.4e-2 and the bond 133, 92, 54, 30, 17 for Δt = 0.4, 0.2, 0.1, 0.05, 0.025; at tol = 1e-9 the error is 1.7e-7 at Δt = 0.4 and 1.9e-4 at Δt = 0.1 (exponential bath at tol = 1e-7: 6.2e-7 and 6.9e-5). The memory cutoff is not the cause: n_c above the automatic value gives identical results (the build resets while the bond is 1). Shown in issue #3 (comment of 2026-12-09); T15(b) therefore uses Δt = 0.4. Whether the compression can be improved is an open question. Already documented in `docs/src/troubleshooting.md:5`: "Fixing the tolerance while decreasing the time-step will yield lower bond dimensions and thus convergence with respect to the bond dimension can be lost." | `unitempo_base.jl` (`uniTEMPO`, iTEBD compression) | T16; every Δt-convergence test |
| K20 | *Known behaviour, on record in issue #9.* `evolve` on a `uniTEMPO` tensor does not preserve the trace: after a transient of ~20 steps, tr ρ(n) falls linearly in n, by ~8–15·`tol` per step (T15 probe, exponential bath, Δt = 0.1: 1 − tr ρ = 8.4e-4, 7.5e-6, 1.5e-7 at n = 1000 for tol = 1e-7, 1e-9, 1e-11). Pure dephasing: the drift is n(1 − λ), λ the leading eigenvalue of `q[:, 1, :, 1]`; `get_boundaries_uniTEMPO` discards the `eigsolve` eigenvalue and `q` is not rescaled. With `s = σx`, `h_s = 0.2σz + 0.4σy` the drift has the same size (6.3e-4 at n = 1000, tol 1e-7) and rescaling `q` by λ does not remove it (`v_l` is not an exact left eigenvector of the trace map, residual ~6e-5), so there is no one-line fix. Tests bound \|tr ρ(n) − 1\| by a multiple of n·tol. The per-step drift is larger at smaller Δt (T16 model, s = σx with h_s: 91·tol per step at Δt = 0.1, 130–170·tol at Δt = 0.05, tol = 1e-12 to 1e-13); T16 bounds it by 1e3·n·tol. Related: ρ(n) is Hermitian only up to an error that tol does not set: it grows as tol falls and the bond dimension grows. max ‖ρ − ρ†‖: 1.5e-12 → 2e-11 for T15(a) at tol 1e-7 → 1e-11 (bond 12 → 25); 3.8e-9 for T15(b) at tol 1e-9 (bond 510, 25 steps); ~1e-8 → 8e-8 for the T16 model at Δt = 0.05, tol 1e-12 → 1e-14 (bond 23 → 48, 200 steps). Not from the boundary vectors (identical with the full-ED and the Krylov backend of `get_boundaries_uniTEMPO`); cause not established. T15 bounds it by 1e-8. In pure dephasing, \|ρ₁₁ − ρ₂₂\| grows linearly at rounding level (≤ 8e-14 per step); T15 bounds it by 1e-12·n. | `unitempo_base.jl` (`get_boundaries_uniTEMPO`, iTEBD compression) | T15; every long-time test |

### 8.3 Error handling (minor)

| # | Issue | Where | Proposed fix | Reached in |
|---|---|---|---|---|
| K16 | Errors are thrown as plain strings (`throw("…")`), so `@test_throws ErrorException` cannot catch them. Fixed for `process_tensor` in T10 (B16). | `uniform_process_tensors.jl:567, 584` (fixed); `unitempo_base.jl:372, 510` | Use `error("…")`. | T10 (done), T13 (done: B21) |
| K17 | `new_rank` throws `UndefVarError` for an unknown truncation scheme. | `uniform_process_tensors.jl:915` | Throw `ArgumentError`. | T13 (done: B21) |
| K18 | *Confirmed: B26, fixed in T24; checked in T24(c).* Time steps are compared with `==` in `combine_no_trotter` and `triangular_combine`, but with `≈` in `+`. A tensor produced by `pt^y` can fail the `==` check by rounding alone. | `uniform_process_tensors.jl:133, 937` | Use `≈`. | T24 |

### 8.4 Docstrings that disagree with the code (K3)

| # | Where | Issue → fix |
|---|---|---|
| a | `uniform_process_tensors.jl:10` | `UnfiromPTMPO` → `UniformPTMPO` |
| b | `:31` | lists `two_point_correlations_freq`, which does not exist → `two_point_correlations_fourier` |
| c | `:99` | citation "Nature Physics 18, 6 662-668" → "18, 662–668" |
| d | `:178` | `Φ::AbstractArray{<:Number,4}` → `AbstractMatrix{<:Number}` |
| e | `:205–207` | argument order `(Δt, H, ρ_0, L_ops)` → `(Δt, H, L_ops, ρ_0)`; "GKLS" → "GKSL", as in the function name |
| f | `:250–257` | the example calls `evolve(pt, n, ρ_0; …)` → `evolve(pt, ρ_0, n; …)`; "systm"; `return_full` is not described |
| g | `:311` | "iterventions", "th^e" |
| h | `:332` | `channel_to_choi(x::AbstractArray{<:Number,4})` → `AbstractMatrix` |
| i | `:409` | default `h_s = zeros(…)` → `nothing` |
| j | `:431–432` | `ρ_t::AbstractArray{<:Number,3}` → a vector of matrices |
| k | `:545` | `pt_tensor_to_choi` → `pt_to_choi` |
| l | `:586` | signature has two `;` and default `h_s = zeros(…)` → one `;` and `nothing` |
| m | `:620` | the form that takes `ρ_0` is called "stationary"; "evalutated" |
| n | `:694, 708, 760` | "evalutated" |
| o | `:711` | the second (stationary) signature repeats the `ρ_0` form → drop `ρ_0` |
| p | `:705–767` | three- and four-point functions require superoperators (unlike the two-point function), and the layout of the output matrix (rows ω₃₄, columns ω₁₂) is not stated |
| q | `:775` | assertion message "lenghts" |
| r | `:900` | `:àbs` → `:abs` |
| s | `:934` | "Requires doing an orthogonalization first", but the function orthogonalizes internally |
| t | `unitempo_base.jl:148` | refers to "the original s_diff vector" → `s_vals` |
| u | `unitempo_base.jl:277–294` | `ftype` is not described; neither is the meaning of a Vector or Array `bcf` (precomputed η) |
| v | `unitempo_base.jl:503` | warning says "rtol value"; the single-operator version says "tol value" |
| w | `uniform_MPS.jl:1` | "Verstraetem" → "Verstraete" |
| x | `ext/UniTEMPOITensorsExt.jl:11` | "Julias" → "Julia's" |
| y | `uniform_process_tensors.jl:311` | "where `N` in the number" → "is the number" |
| z | `uniform_process_tensors.jl:545` | `μ^i_{I/0}` → `μ^i_{I/O}` |

### 8.5 Comments and leftovers (no behaviour change)

- `uniform_process_tensors.jl:718–749`: unreachable old implementation after `return` in `three_point_correlations_fourier`.
- `ext/UniTEMPOITensorsExt.jl:25`: stray `i_s` statement.
- Comment typos: "builing" (`unitempo_base.jl:298`), "thats" (`uniform_process_tensors.jl:718`), "specifing" (`:854`). The comment "time s (n_2)" at `:470` should say t.
- Warning text: "opertors" (`unitempo_base.jl:436`).

### 8.6 Outside this branch's scope (for the docs branch)

- `docs/src` typos: funcion, callabe, dynmaics, forerver, intialize, reserviors, evironments, independet, smalles, and the link text "frourier"; also the claim in K13 (B07).
- `examples/` typos: copuling, psuedomode; the sign question in K6.
- `docs/src/examples/process_tensors.md:39` writes `t_2 - t_2` where `examples/process_tensors.jl` has `t_2 - t_1`.
- `docs/src/advanced.md:44` calls `truncate(pt, 1e-8)` unqualified, which fails after `using UniformTEMPO` (K7); since B12 it must read `UniformTEMPO.truncate(pt, 1e-8)`.
- Installation (B28): recommend the latest Julia patch release that contains the fix of LinearAlgebra.jl #1803 (matrix `log` wrong at random for matrices larger than 64 × 64; affects `combine_no_trotter` and `two_point_correlations_fourier_schur`). Backports were listed for the 1.10, 1.13 and 1.14 lines, none for 1.11 or 1.12 (1.11.7 and 1.12.0 affected here). Check which release first includes it before writing the version (decided 2026-12-09; installing 1.13.4 to verify was deferred).

### 8.7 How these are fixed

- **Decided (2026-12-07):** all fixes, docstrings included, are made on this branch; the docs branch is created only after the test suite is complete. Files under `docs/` stay untouched, or are touched minimally.
- **Decided (2026-12-07):** sections 8.4–8.5 (docstrings, typos, leftover code) are fixed in one cleanup commit before T01, logged as a single `bug.md` entry (B01) of about one page. Docstrings of the multi-time correlation functions get only the fixes listed in 8.4; their notation is left to D5.
- **Decided (2026-12-07):** sections 8.1 and 8.3 are fixed inside the test that exposes them: the test fails first, the fix is approved, and it goes into that test's commit with its `bug.md` entry. Section 8.2 items are checked in their tests and reported only if confirmed.
- **Decided (2026-12-07):** K7 (`truncate`) is settled at T07.
- **Decided (2026-12-07):** K11 is open as issue #3 (B03), which stays open. The fix and the cubature tolerance are discussed with the collaborators before this branch is merged; T01 tracks it with `@test_broken`.
- **Decided (2026-12-08):** B03 is fixed on this branch, in its own commit before T14, with the fix proposed in #3. T14's identities (one bath α₁ + α₂ against two baths) differed by 1.7e-5 at any `tol` with the old η₁, and agree at the `tol` level with the fix. Issue #3 stays open, with the evidence, for the review of the pull request.
- **Decided (2026-12-07):** after the cleanup commit, a second scan checks that similar functions take their arguments in a consistent way (order, names, accepted types, defaults), to remove ambiguities. Its results are reported before T01 and recorded here as section 8.8.

### 8.8 Consistency of similar functions

Second scan on 2026-12-07, after the cleanup commit (B01): do similar functions take their arguments in the same way (order, names, accepted types, defaults)? C1, C3 and C9 are fixed (B02). **Decided (2026-12-07):** every other item is fixed in the test that reaches it, after the usual report and approval. Changes that alter how a function is called, or that touch existing assertions or examples, need explicit approval at that test.

| # | Issue | Where | Proposed fix | Fixed in |
|---|---|---|---|---|
| C1 | `ρ_0` is the bath state in the `UniformPTMPO_from_*` constructors but the system state everywhere else; the `kron(system, bath)` ordering was not documented. | `uniform_process_tensors.jl:178–216` | Rename to `ρ_b`; state the ordering. | B02 |
| C2 | `delta_t` is the first argument of `UniformPTMPO_from_*` but the second of `UniformPTMPO` and `uniTEMPO`; `UniformPTMPO_from_GKSL(delta_t, H, L_ops, ρ_b)` is not `from_hamiltonian(delta_t, H, ρ_b)` plus a trailing argument. | constructors | **Kept** (decided at T02). The order is documented in the docstrings (B02); reordering would break `examples/spin_boson.jl`, `examples/jaynes_cummings.jl` and the existing assertion in `test_uniform_process_tensors.jl:30`. | T02 (done) |
| C3 | `floquet_process_tensor(pt, h_s, Δt)`: `Δt` is the period, elsewhere the time step. | `:815` | Rename to `T`. | B02 |
| C4 | `tol` has three meanings. `uniTEMPO` (default `:rel`) keeps singular values until their cumulative sum reaches 1−tol of the total. `truncate` keeps sᵢ/s₁ > tol. `triangular_combine` keeps s1ᵢs2ⱼ > tol·s1₁s2₁. `:abs` is relative to the largest singular value. No docstring states the criterion. | `new_rank`, `truncate`, `triangular_combine`, `uniTEMPO` | State the criterion in each docstring; decide on the name `:abs`. | T07 (`truncate`, done: B12), T13 (`uniTEMPO`, `new_rank`, done: B22; name `:abs` kept), T24 |
| C5 | `cap_rank` silently caps the bond dimension; `max_rank` throws. Similar names, opposite behaviour. | `uniTEMPO` | Decide on clearer names or docstring wording. | T13 (done: B22, docstring wording; names kept) |
| C6 | Combination functions check time steps differently and only `+` accepts Δt with 2Δt. | `+`, `combine_no_trotter`, `triangular_combine` | As K8 and K18. | T21, T24 |
| C7 | `process_tensor` declares `h_s::Function`, then throws a string. | `:563, 582` | As K16. | B16 (T10) |
| C8 | `evolve`, `channel` and `two_point_correlations` have public positional-`h_s::Function` methods (dispatch helpers), so a time-dependent `h_s` can be passed positionally or as keyword; only the keyword form is documented. Every other function takes an optional `h_s` as a keyword. Also for T18: the stationary `two_point_correlations` docstring (`:452`) lists `Function` for `h_s`, but the method (`:489`) accepts only a matrix. | `:279, 377, 493` | **Decided (T04):** rename each helper to an unexported function (`evolve_time_dependent`, …) called from the keyword method; the optional `h_s` is then a keyword everywhere (B08). | T04 (`evolve`, done), T05 (`channel`, done); `two_point_correlations` deferred to #14 |
| C9 | Every `ρ_0` accepts a system density matrix or a full `bond_dim × d²` state; only `evolve` said so. | all functions taking `ρ_0` | One sentence per docstring. | B02 |
| C10 | Operator forms: two-point functions take plain operators (left-acting) or superoperators; `susceptibility` only plain operators; three- and four-point only superoperators. | correlation functions | D5. | D5 |
| C11 | Argument order and labels: time-domain functions put times before operators `(ρ_0, n_1, n_2, o_1, o_2)`, Fourier ones after `(ρ_0, o_1, o_2, ω)`; the four-point one interleaves `(ω_12, n_23, ω_34)` and returns rows ω_34, columns ω_12; `n_2` is an interval, `n_23` is named by an operator pair, `process_tensor` takes absolute steps. | correlation functions, `process_tensor` | D5. | D5 |
| C12 | Incomplete stationary/transient pairs: `susceptibility` only stationary, `two_point_correlations_fourier_schur` only transient; no time-domain three- or four-point function. | correlation functions | D5. | D5 |
| C13 | The stationary forms drop the positional `ρ_0`, so `two_point_correlations_fourier(pt, ρ_0, o_1, ω)` (with `o_2` forgotten) silently runs the stationary method with `o_1 := ρ_0`. | `:628, 654` | D5; for example `ρ_0` as a keyword. | D5 |
| C14 | The transform convention `∫₀^∞ e^{+iωt}` is not stated; examples evaluate at −ω (K6). | Fourier functions | D5. | D5 |
| C15 | Small naming mismatches. `compute_η(bcf, delta_t, n)` reverses the order used by `uniTEMPO` and `exact_gaussian_influence`, and returns n+1 values. The same Liouville path is `μ_path` in `pt(μ_path)` and `ν_path` in `exact_gaussian_influence`. `steadystate` has an uppercase keyword `ED`. `spectrum`'s `enforce_physical` is untyped. `UniformPTMPOITensor` stores `(v_l, v_r)`, `UniformPTMPO` stores `(v_r, v_l)`. | various | Decide per item. | T01 (`compute_η`, path names), T08 (`enforce_physical::Bool`, done: B15), T09 (`ED` kept, documented in `docs/src/troubleshooting.md:35`), T26 |
| C16 | The two Choi functions lay out input and output in opposite order. `choi_channel` returns matrices with the input in the first `kron` factor. `pt_to_choi` returns a tensor `Y[i₀, i₁, …; i₀′, i₁′, …]`, whose column-major reshape into a matrix puts the input in the second factor. Both are correct and documented for what they return. | `choi_channel`, `pt_to_choi` | No change. T10 checks that, for one step without ρ₀, the two agree once the factors are swapped. | T10 (checked) |

## 9. Decisions

| # | Decision | Status |
|---|---|---|
| D1 | Shared exact-reference helpers: one file, `test/exact_references.jl`, with small documented functions. This is an exception to the "no helpers" rule. Created in T02 with `annihilation` (not `bdestroy`, which would clash with the top-level `bdestroy` of `test_uniform_process_tensors.jl`), `superoperator`, `lindbladian`, `ptrace_bath`, `random_density_matrix` and `random_hermitian`. Later tests add what they need, for example `exact_steadystate`. Test files include it through a guard, `isdefined(@__MODULE__, :lindbladian) \|\| include(…)`, because a second `include` prints method-overwrite warnings under `Pkg.test()`. | **accepted** |
| D2 | Test dependencies: add `[extras]` and `[targets]` to `Project.toml` with `Test`, `Random`, `SpecialFunctions`, `ITensors` and `OrdinaryDiffEq`, together with T01. This also fixes K5. | **accepted** |
| D3 | Isolating the extension tests (K2): a separate `julia` process, or running them last and restoring the backend afterwards. The lean is the second. **Running, decided at T26:** the extension tests need their weak dependencies, which only the test target installs, so they run under `Pkg.test()`; `test/runtests.jl` skips them with a note when the package cannot be loaded (no global installs, the package stays light). **Backend, decided before T27:** T27 runs last and restores `local_channel_default_backend` at its end (no separate process). | **accepted** |
| D4 | File layout, revised 2026-12-07: one file per test ID, one folder per source area, all listed explicitly in `test/runtests.jl` (which fixes the order; the extensions run last, see D3). Each file is a plain `@testset` with its own `using` lines, so it also runs on its own. Folders: `test/unitempo/` (T01, T12–T14), `test/process_tensors/` (T02–T11, T25), `test/physics_benchmarks/` (T15–T24; "benchmark" in Julia usually means timing), `test/extensions/` (T26–T27). Files are named `tNN_<short_name>.jl`, e.g. `test/unitempo/t01_compute_eta.jl`. The pre-existing files `test_unitempo.jl`, `test_uniform_process_tensors.jl` and `test_uniform_MPS.jl` stay as they are. **Revised 2026-12-09 (user's decision, after T27):** their assertions that T01–T27 repeat with independent references and tighter tolerances are retired (all of `test_uniform_process_tensors.jl`: T02, T03, T05, T07, T04/T18; the path and option checks of `test_unitempo.jl`: T12, T13); the helper checks with no other direct coverage are moved unchanged into T28 (`degeneracy_filter`, `check_commuting`) and T29 (`left_orthogonalize`, `right_orthogonalize`, `fixed_points`). `@safetestset` (SafeTestsets.jl, one module per file) was considered and set aside for now. | **accepted** |
| D5 | Multi-time correlations (also C10–C14 in section 8.8), in time and in frequency (`two_point_correlations`, `two_point_correlations_fourier`, `two_point_correlations_fourier_schur`, `susceptibility`, `three_point_correlations_fourier`, `four_point_correlations_fourier`): unify their notation and possibly implement a general multi-time correlation function. Known points: the docstrings mix absolute times and time intervals (`⟨o_4(t)o_3(τ+T)o_2(τ)o_1(0)⟩`, while the transforms run over the intervals between operators); the three-point function names its second frequency `ω_23`, the four-point one `ω_34`; the two-point functions accept plain operators, the three- and four-point ones only superoperators; there is no time-domain three- or four-point function. **Decided before T18 (2026-12-09):** non-breaking unification only. (1) Docstrings in interval notation, `t_ij` between `o_i` and `o_j` and `ω_ij` conjugate to it; the names `ω_12`, `ω_23`, `ω_34` stay. (2) The sign stays `C(ω) = ∫₀^∞ dt e^{+iωt} c(t)`, each mode a Lorentzian `−a_k/(iω + γ_k)`, documented in `two_point_correlations_fourier` and referred to by the others; all routines checked against the exact resolvent (B31; the Schur variant had the opposite sign, B32, fixed). (3) The three- and four-point functions accept plain (left-acting) operators, through one helper `as_superoperator`. (4) The axis order stays (rows `ω_23`/`ω_34`, columns `ω_12`), documented. (5) A general multi-time function is future work: issue #14 (enhancement). Two suspects found by reading go to T20: the `@assert size(h_s)` of `four_point_correlations_fourier` fails for `h_s = nothing`, and the same-length restriction comes from a transposed allocation of `C`. | **accepted** |

## 10. Final pass: points to revisit

To check once every planned test is written, before the pull request.

- **Open `@test_broken`.** T24(b) three checks and T24(c) one check for B25 (`combine_no_trotter`): turn into `@test` when the fix lands. B27 (canonical form at large χ) has no broken check: T24 avoids `truncate` at χ = 676.
- **Runtime of T21.** 83 s standalone, about 51 s in the suite (full suite about 166 s after T21). Most of it is the two multi-operator builds of T21(b) at tol = 1e-12 (~33 s). Kept at 1e-12 on purpose (user's decision at T21): at 1e-11 the Δt ratio drops to 3.88 (band [3.7, 4.3] needed) and the test is about 14 s faster. Revisit together with the total suite runtime.
