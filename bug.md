# Findings of the SciPost test suite

Bugs and fixes found while building the test suite on branch `test/2-scipost`. Each entry names the test that found it; `git log --grep <test ID>` gives the commit. The test specifications are in `test_plan.md`.

## B01: Docstrings that disagree with the code, typos and dead code (minor)
Found in the code scan before T01 (`test_plan.md` §8.4–8.5; commit `docs: fix docstrings, typos and dead code in src and ext`). Status: fixed in that commit.

**Problem.** Several docstrings give signatures, argument orders or defaults that differ from the code, so a call copied from them fails with a `MethodError`. The most visible, in `src/uniform_process_tensors.jl`:
```julia
# evolve, usage example (line 256): n and ρ_0 swapped
ρ_t = evolve(pt, n, ρ_0; h_s=h_s)
# UniformPTMPO_from_GKSL (line 205): the method takes L_ops before ρ_0
UniformPTMPO_from_GKSL(delta_t::Real, H::AbstractMatrix{<:Number}, ρ_0::AbstractMatrix{<:Number}, L_ops)
# spectrum (line 586), likewise steadystate (line 409): the default h_s is `nothing`, and two `;`
spectrum(pt::UniformPTMPO; h_s::AbstractMatrix{<:Number}=zeros(pt.s_dim, pt.s_dim); enforce_physical=false)
```
Other docstring errors:
- they name functions that do not exist (`two_point_correlations_freq`, `pt_tensor_to_choi`);
- they give wrong argument types: `AbstractArray{<:Number,4}` for the matrices of `UniformPTMPO_from_channel` and `channel_to_choi`, and `AbstractArray{<:Number,3}` for the vector of states in `expect`;
- the stationary form of `three_point_correlations_fourier` is listed with a `ρ_0` argument, and the `ρ_0` form of `two_point_correlations_fourier` is called "stationary";
- `triangular_combine` asks for an orthogonalization that it already does internally;
- the `uniTEMPO` docstring says nothing about `ftype`, or about passing a precomputed `bcf`;
- the three- and four-point functions say nothing about requiring superoperators, or about the layout of their output.

There were also:
- 32 lines of unreachable code after `return` in `three_point_correlations_fourier` (an older implementation);
- a stray `i_s` statement in `ext/UniTEMPOITensorsExt.jl`;
- typos in docstrings, comments and two warnings ("opertors", and "rtol value" where the argument is `tol`).

**Fix.** Only docstrings, comments, messages and unreachable code change; nothing that runs behaves differently. For example:
```julia
ρ_t = evolve(pt, ρ_0, n; h_s=h_s)
UniformPTMPO_from_GKSL(delta_t::Real, H::AbstractMatrix{<:Number}, L_ops, ρ_0::AbstractMatrix{<:Number})
spectrum(pt::UniformPTMPO; h_s::Union{Nothing,AbstractMatrix{<:Number}}=nothing, enforce_physical::Bool=false)
```
New docstring text:
- `evolve`: what `return_full=true` returns.
- `uniTEMPO`: `ftype`, and `bcf` given as precomputed η values. For one operator this is a vector from `compute_η`; for several it is an `n × m × m` array, computed with `delta_t / 2` when the operators do not commute.
- `three_point_correlations_fourier` and `four_point_correlations_fourier`: the operators must be superoperators. Output rows are indexed by `ω_23` (three-point) or `ω_34` (four-point), and columns by `ω_12`. Both frequency vectors must have the same length.

`three_point_correlations_fourier` still calls `four_point_correlations_fourier` with zero waiting time; only the dead code after that `return` is gone. The time and frequency notation of the multi-time correlation functions is left to decision D5. The full list of items is in `test_plan.md` §8.4 (a–z) and §8.5.

## B02: Ambiguous argument names and undocumented state conventions (minor)
Found in the consistency scan before T01 (`test_plan.md` §8.8, items C1, C3, C9; commit `docs: clarify argument names and state conventions in src`). Status: fixed in that commit.

**Problem.** In `src/uniform_process_tensors.jl`, the same name meant different things in similar functions:
- In `UniformPTMPO_from_channel`, `_from_hamiltonian` and `_from_GKSL`, `ρ_0` is the *bath* state. Everywhere else `ρ_0` is the system (or system-bath) initial state. The ordering `kron(system, bath)` of `H`, `L_ops` and `Φ` was not stated.
- In `floquet_process_tensor(pt, h_s, Δt)`, `Δt` is the drive period, while everywhere else Δt is the time step.
- Every `ρ_0` accepts a system density matrix or a full `bond_dim(pt) × s_dim^2` state, but only `evolve` hinted at it.

**Fix.** Arguments renamed (positional, so no call changes) and docstrings extended:
```julia
UniformPTMPO_from_GKSL(delta_t::Real, H::AbstractMatrix{<:Number}, L_ops, ρ_b::AbstractMatrix{<:Number})
floquet_process_tensor(pt::UniformPTMPO, h_s::Function, T::Real)
```

## B03: Diagonal tile of `compute_η` loses relative accuracy at small Δt (minor)
Found in T01 (`test(T01): compute_η and exact_gaussian_influence against closed forms`). Status: fixed after T13 (`fix(B03): ...`), before T14; [issue #3](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/3) stays open for review.

**Problem.** At `src/unitempo_base.jl:36–37` the diagonal tile η₁ = ∫₀^Δt dt₁ ∫₀^t₁ dt₂ α(t₁−t₂) is a 2D cubature over the square, with the integrand set to zero below the diagonal and `abstol=1e-7`:
```julia
eta[i] = (hcubature_v(bcf_mod_re, [(i - 1) * delta_t, 0], [(i) * delta_t, delta_t], abstol=1e-7))[1]
eta[1] += im * (hcubature_v(bcf_mod_im, [0, 0], [delta_t, delta_t], abstol=1e-7))[1]
```
The discontinuity slows convergence, and η₁ ≈ α(0)Δt²/2 shrinks with Δt, so the relative error grows: 3.6e-5 at Δt = 0.1, 2.4e-3 at Δt = 0.01. The pure-dephasing coherence at t = 10 is off by 1.2e-4 at Δt = 0.01, more than at Δt = 0.1 (1.6e-5). The error also depends on how the BCF is written: η₁(α₁ + α₂) − η₁(α₁) − η₁(α₂) = 6e-8, so two baths on `[σz, σz]` and one bath α₁ + α₂ on σz differ by 1.7e-5 along 400 steps at any `tol` (found while preparing T14).

**Fix.** As proposed in #3: the same tile as a smooth 1D integral, η₁ = ∫₀^Δt dτ (Δt − τ) α(τ); the square tiles keep `hcubature_v`:
```julia
function tile_1(τ, v)
    @. v[1, :] = real((delta_t - τ) * bcf(τ))
    @. v[2, :] = imag((delta_t - τ) * bcf(τ))
end
val, _ = hquadrature_v(2, tile_1, 0, delta_t; reltol=1e-10, error_norm=Cubature.L2)
eta[1] = val[1] + im * val[2]
```
Relative error of η₁ now 3e-15 to 3e-13 at Δt = 0.1 to 0.01; T01's three `@test_broken` are now `@test`.

## B04: `Pkg.test()` fails because no test dependencies are declared (minor)
Found in T01 (`test(T01): compute_η and exact_gaussian_influence against closed forms`). Status: fixed in T01.

**Problem.** `Project.toml` had no `[extras]` and `[targets]`, so `Pkg.test()` stopped with `Package Test not found`; the suite only ran as `julia --project=. test/runtests.jl`.

**Fix.** Test dependencies declared (decision D2 in `test_plan.md`):
```toml
[extras]
ITensors = "9136182c-28ba-11e9-034c-db9fb085ebd5"
OrdinaryDiffEq = "1dea7af3-3e70-54e6-95c3-0bf5283fa5ed"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
SpecialFunctions = "276daf66-3868-5448-9aa4-cd146d93841b"
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[targets]
test = ["ITensors", "OrdinaryDiffEq", "Random", "SpecialFunctions", "Test"]
```

## B05: Undocumented return length of `compute_η` and path index convention (minor)
Found in T01 (`test(T01): compute_η and exact_gaussian_influence against closed forms`; item C15 of `test_plan.md` §8.8). Status: fixed in T01.

**Problem.** `compute_η(bcf, delta_t, n)` returns `n + 1` tiles, which its docstring did not say. The path index of `pt(μ_path)` and of `exact_gaussian_influence(…, ν_path)` was undocumented, and the two used different names.

**Fix.** The docstrings define the tiles, the `n + 1` length and the index `μ = i + (j - 1) * d` for `ρ[i, j]`; `ν_path` is renamed to `μ_path` (positional, no call changes):
```julia
exact_gaussian_influence(s::AbstractMatrix{<:Number}, delta_t::Real, bcf::Function, μ_path::AbstractVector{<:Int})
```
The argument order of `compute_η`, which differs from `uniTEMPO`, is kept so that existing scripts do not break.

## B06: The `UniformPTMPO_from_*` constructors accept a non-positive time step (minor)
Found in T02 (`test(T02): UniformPTMPO constructors against exact joint evolution`). Status: fixed in T02.

**Problem.** `UniformPTMPO(s_dim, delta_t)` asserts `delta_t > 0`. `UniformPTMPO_from_hamiltonian`, `UniformPTMPO_from_GKSL` and `UniformPTMPO_from_channel` accept `delta_t ≤ 0` without complaint, and return a process tensor with that step. For a GKSL generator, a negative step gives `exp(-𝓛|Δt|)`, which is not completely positive. The check was missing at `src/uniform_process_tensors.jl:182`:
```julia
function UniformPTMPO_from_channel(delta_t::Real, Φ::AbstractMatrix{<:Number}, ρ_b::AbstractMatrix{<:Number})
    e_dim = size(ρ_b, 1)
```
**Fix.** The same assertion as in `UniformPTMPO(s_dim, delta_t)`, in `UniformPTMPO_from_channel`, which the other two constructors call:
```julia
function UniformPTMPO_from_channel(delta_t::Real, Φ::AbstractMatrix{<:Number}, ρ_b::AbstractMatrix{<:Number})
    @assert delta_t > 0 "Time step delta_t should be positive."
    e_dim = size(ρ_b, 1)
```

## B07: The troubleshooting page says the Trotter error is linear without OrdinaryDiffEq (minor)
Found in T04 (`test(T04): evolve with a time-dependent Hamiltonian converges at second order`; K13 of `test_plan.md`). Status: open, to be fixed on the docs branch (`test_plan.md` §8.6).

**Problem.** `docs/src/troubleshooting.md:29`, on driven systems:
```
For driven systems it is moreover recommended to load `OrdinaryDiffEq` package in order to activate exact integration of the local dynmaics. Otherwise the Trotter error will be linear.
```
Without OrdinaryDiffEq, `local_channel` (`src/uniform_process_tensors.jl:241`) evaluates `h_s` at the midpoint of each half step, and `evolve` applies half step, process tensor, half step: a symmetric splitting, second order in `delta_t`. T04 measures an error ratio of 4.00 per halving of Δt. The sentence also contradicts `troubleshooting.md:5` ("Convergence with the Trotter step `delta_t` is quadratic").

**Proposed fix** (docs branch), replacing the last sentence:
```
Otherwise the local dynamics within a time step is approximated by the midpoint rule, which is also second order in `delta_t`.
```

## B08: Undocumented public methods taking a time-dependent `h_s` positionally (minor)
Found in T04 (`test(T04): evolve with a time-dependent Hamiltonian converges at second order`; C8 of `test_plan.md` §8.8). Status: fixed in T04 for `evolve` and in T05 for `channel`; `two_point_correlations` deferred to #14.

**Problem.** Every exported function takes an optional `h_s` as a keyword. Julia does not dispatch on keywords, so `evolve`, `channel` and `two_point_correlations` forward a function `h_s` to a second method that takes it positionally. Those methods were public but undocumented, so `evolve(pt, ρ_0, n, h)` worked for a function `h` and raised a `MethodError` for a matrix. At `src/uniform_process_tensors.jl:263, 279`:
```julia
        return evolve(pt, ρ_0, n, h_s, return_full=return_full)
function evolve(pt::UniformPTMPO, ρ_0::AbstractMatrix{<:Number}, n::Int, h_s::Function; return_full::Bool=false)
```
**Fix.** The helper is renamed to an unexported function with a docstring; its body is unchanged, so the keyword call gives identical results:
```julia
        return evolve_time_dependent(pt, ρ_0, n, h_s; return_full=return_full)
function evolve_time_dependent(pt::UniformPTMPO, ρ_0::AbstractMatrix{<:Number}, n::Int, h_s::Function; return_full::Bool=false)
```
Nothing in `examples/`, `docs/`, `ext/` or `test/` used the positional form.

In T05, `channel(pt, n, h_s::Function)` likewise became `channel_time_dependent`. It also gains the assertion `"Function h_s must return a matrix."` of `evolve`, so that a scalar `h_s` is rejected with the same message by both functions.

## B09: The `choi_channel` docstring does not state the Choi convention (minor)
Found in T05 (`test(T05): channel and choi_channel`). Status: fixed in T05.

**Problem.** `choi_channel` (`src/uniform_process_tensors.jl:412`, docstring) returned Choi states without saying how they are normalised or which `kron` factor is the input; `pt_to_choi` documents its layout. From `channel_to_choi` (`:343`), the state is `C = (1/d) Σ_kl |k⟩⟨l| ⊗ Φ(|k⟩⟨l|)`.

**Fix.** One sentence added to the docstring:
```
Returns the Choi state ``C = (1/d) Σ_{kl} |k⟩⟨l| ⊗ Φ(|k⟩⟨l|)`` of each channel, normalised to unit trace, with the input in the first and the output in the second factor of `kron`.
```
T05 checks `choi_channel` against this definition.

## B10: `pt^y` accepts a power y ≤ 0, giving a time step ≤ 0 (minor)
Found in T06 (`test(T06): process tensor algebra ^ and *`). Status: fixed in T06.

**Problem.** `^(pt, y)` (`src/uniform_process_tensors.jl:147`) builds the result with the struct's default constructor, which has no check, so `pt^0` returns `delta_t = 0` and `pt^y` with y < 0 returns a negative time step with a power of `q⁻¹`, which is not a CP map. This bypasses the `delta_t > 0` rule of `UniformPTMPO(s_dim, delta_t)` and of the constructors (B06):
```julia
function ^(pt::UniformPTMPO, y::Real)
    q = reshape(pt.q, size(pt.q, 1) * size(pt.q, 2), :)
```
**Fix.**
```julia
function ^(pt::UniformPTMPO, y::Real)
    @assert y > 0 "Power y should be positive."
    q = reshape(pt.q, size(pt.q, 1) * size(pt.q, 2), :)
```
The only calls in the package, in `+` (`a^0.5`) and `floquet_process_tensor` (a positive ratio), are unaffected. A literal `pt^-1` never reaches `^`: Julia rewrites it as `inv(pt)`, which has no method.

## B11: The `*` docstrings do not say what Φ is or when it acts (minor)
Found in T06 (`test(T06): process tensor algebra ^ and *`). Status: fixed in T06.

**Problem.** The docstrings of `*(pt, Φ)` and `*(Φ, pt)` (`src/uniform_process_tensors.jl:155, 167`) said only "Combine a process tensor with a channel Φ on the right" (left). They did not say that Φ is a `s_dim^2 × s_dim^2` matrix acting on `vec(ρ)`, nor that `pt * Φ` applies Φ before each time step and `Φ * pt` after it.

**Fix.** Both docstrings now read, with "left" and "after" in the second:
```
Combine a process tensor with a channel `Φ` on the right: `Φ`, a `s_dim^2 × s_dim^2` matrix acting on `vec(ρ)` (as returned by `channel`), is applied to the system before each time step of `pt`.
```
T06 checks the order with two non-commuting channels.

## B12: `truncate` clashes with `Base.truncate`, and its docstring omits the criterion (minor)
Found in T07 (`test(T07): truncate`; K7 and C4 of `test_plan.md`). Status: fixed in T07.

**Problem.** `truncate` was exported (`src/UniformTEMPO.jl:21`), but Base also exports `truncate`. After `using UniformTEMPO`, an unqualified `truncate(pt, tol)` was therefore an `UndefVarError`, and `Base.truncate` was hidden too. The docstring said only "based on a tolerance `tol`"; neither the criterion nor `pre_svd` was documented.

**Fix.** `truncate` is no longer exported. `UniformTEMPO.truncate`, used by the tests and by `docs/src/reference.md`, is unchanged. Its docstring, and the list of related functions in the `UniformPTMPO` docstring, name it `UniformTEMPO.truncate`, and it now states:
```
The process tensor is brought into the canonical form of a uniform MPS, with the boundary `v_r v_lᵀ` included as an extra physical component, and bond indices with singular values `s_i / s_1 ≤ tol` are discarded. With `pre_svd=true` the tensor is first compressed by an SVD over its physical index with a cutoff of 1e-14.
```
`docs/src/advanced.md:44` still calls `truncate(pt, 1e-8)` unqualified; that is fixed on the docs branch (§8.6).

## B13: The error of `truncate` scales as √tol, not as tol (minor)
Found in T07 (`test(T07): truncate`). Status: docstring fixed in T07; whether the scaling is expected is open in issue #4.

**Problem.** `truncate` (`src/uniform_process_tensors.jl:913`) cuts by the Schmidt values of the uniform-MPS norm, which do not bound the error of the process-tensor contraction. The change of gauge alone is exact (2e-13), but on the T02(b) pseudomode tensor (bond dimension 36) the error of `channel` after a cut is 1.1e-5, 7.7e-5, 1.3e-3 and 1.8e-2 for `tol` = 1e-12, 1e-10, 1e-8 and 1e-6, about 10 √`tol`. A `uniTEMPO` tensor shows 1.5–4.4 √`tol`. Path values `pt(path)` hide the effect: at `tol = 1e-12` they agree to 4e-14.

**Fix.** One sentence added to the docstring:
```
`tol` is a cutoff on the singular values, not on the error of the dynamics, which can be much larger (it scales roughly as √`tol` in the tests); check convergence by lowering `tol`.
```
T07 checks only that the error shrinks as `tol` shrinks.

**Update (T21).** On the two-bath example of the docs (`docs/src/advanced.md`, bond dimension 10 × 10 = 100), the Bloch vector under `h_s = 0.2σz + 0.4σy` changes by 23–138·√`tol` for cuts at `tol` = 1e-5 … 1e-13 (0.12 at 1e-5, 5.4e-3 at 1e-8, 2.1e-5 at 1e-13): the slope is √`tol`, the prefactor is larger than above, and the change is not monotone in the cut (1.1e-3 at 1e-9, 1.4e-3 at 1e-10). Every cut down to 1e-10 changes the dynamics by more than the error of the uncut tensor against the exact solution (4.9e-4). T21 bounds the change by 100·√`tol` at cuts 1e-6 and 1e-8 and checks that it shrinks between them. Posted on issue #4.

## B14: The canonical form does not converge on a tensor with an unreachable block (minor)
Found in T07 (`test(T07): truncate`). Status: open, for discussion in issue #5; no change to `src/`.

**Problem.** `left_orthogonalize` (`src/uniform_MPS.jl:30`) stops when `r'r ∝ I`. For a process tensor with `q` in both diagonal blocks and zero boundary entries on the copy, this is never met: with the system Hamiltonian inside the GKSL Hamiltonian (N_b = 3 or 6, either `pre_svd`), or with the bath part only and `pre_svd = false`, the iteration runs to its limit of 1e4 steps (about 60 s at bond dimension 72) and warns `left decomposition has not converged 0.1115`. The result is still correct: the copy is removed, and the dynamics agree to 2e-12. A likely cause, not checked further, is that only the first block carries the boundary component, so the blocks grow at different rates.

**Test.** T07 builds the redundant tensor from the bath part only, with N_b = 3 and the default `pre_svd = true`, where the iteration converges.

## B15: The `spectrum` docstring gives a wrong formula and omits the sorting and `enforce_physical` rules (minor)
Found in T08 (`test(T08): spectrum`; also C15 of `test_plan.md` §8.8). Status: fixed in T08.

**Problem.** The docstring of `spectrum` (`src/uniform_process_tensors.jl:602`) stated `q(t)=R*exp.(diagm(γ)*t)*inv(R)`; the broadcast `exp.` exponentiates every entry, turning the off-diagonal zeros into ones. It did not say that `γ` is sorted by `abs(real(γ))`, that the principal logarithm folds frequencies into (−π/Δt, π/Δt], or that `enforce_physical` also clips positive real parts and assumes a unique slowest mode (in a closed system the order of the undamped modes is arbitrary, so it can zero a genuine frequency). The keyword was untyped, `enforce_physical=false`, while the docstring said `::Bool`.

**Fix.** The keyword is `enforce_physical::Bool=false` (a non-`Bool` value already failed in the `if`), and the docstring now reads:
```
Returns the rates `γ = log.(λ) / delta_t` of the eigenvalues `λ` of the transfer matrix (principal logarithm, so frequencies are folded into (−π/delta_t, π/delta_t]), sorted by `abs(real(γ))`, and the eigenvector matrix `R`, such that `q(t) = R * Diagonal(exp.(γ * t)) * inv(R)`, where `q(t)` is the propagator for time `t`.

When setting `enforce_physical=true`, `γ[1]` is set to zero and every `γ` with positive real part is replaced by its imaginary part. This assumes a unique slowest mode, the steady state; with several undamped modes, as in a closed system, their order in `γ` is arbitrary.
```

## B16: `process_tensor` throws a plain string and accepts a negative first step (minor)
Found in T10 (`test(T10): process_tensor and pt_to_choi`; K16 and C7 of `test_plan.md`). Status: fixed in T10.

**Problem.** Both methods of `process_tensor` (`src/uniform_process_tensors.jl:563, 581`) reject a time-dependent `h_s` with `throw("Time-dependent Hamiltonians are not yet implemented …")`, which throws a `String`, not an exception, so `@test_throws ErrorException` cannot catch it. They also accept `n[1] < 0`: the ordering check passes and `q^n[1]` becomes the inverse matrix power, a non-physical propagator, without warning.

**Fix.** In both methods:
```julia
    @assert all(diff(n) .> 0) "Intervention time steps n must be ordered."
    @assert n[1] >= 0 "Intervention time steps n must be non-negative."
    ...
        error("Time-dependent Hamiltonians are not yet implemented for the process_tensor function.")
```
The `throw("…")` calls in `unitempo_base.jl:372, 510` remain for T13 (K16).

## B17: `floquet_process_tensor` accepts a period T ≤ 0 (minor)
Found in T11 (`test(T11): floquet_process_tensor`). Status: fixed in T11.

**Problem.** At `src/uniform_process_tensors.jl:839` the number of steps per period, `m = round(Int, T / pt.delta_t)`, is zero or negative for T < Δt/2. For T < 0 the loop over the period never runs, and the function silently returns the identity (element type `Bool`) with `delta_t = T`. T = 0 fails inside `pt^NaN` with "Power y should be positive.", and 0 < T < Δt/2 fails inside `pt^Inf` with `InexactError`. The docstring did not say that one step of the result is one period, nor that `pt` is rescaled when `T` is not a multiple of `pt.delta_t` (stated only in `docs/src/examples/floquet_dynamics.md`).

**Fix.** At the top of the function:
```julia
    @assert T > 0 "Period T should be positive."
    @assert typeof(h_s(0.0)) <: AbstractMatrix{<:Number} "Function h_s must return a matrix."
    @assert size(h_s(0.0)) == (pt.s_dim, pt.s_dim) "System Hamiltonian has inconsistent dimensions."
    m = max(1, round(Int, T / pt.delta_t)) # closest commensurate time step T/m, at least one step per period
```
The "must return a matrix" assertion matches `evolve` and `channel` (B08). The docstring now states the stroboscopic convention (one step is one period, starting at t = 0) and the rescaling to the closest commensurate step.

## B18: A coupling operator that is hermitian only up to rounding is rejected without a hint (minor)
Found in T12 (`test(T12): uniTEMPO path values and basis handling`; K15 of `test_plan.md`). Status: documented in T12; the check itself is open for discussion in issue #7.

**Problem.** Both `uniTEMPO` methods check `@assert s' == s` (`src/unitempo_base.jl:300, 409`). Operators built from floating-point products are often hermitian only up to rounding: `exp(iH) * σz * exp(-iH)` in 99 of 100 random draws, `V * Diagonal(λ) * V'` from `eigen` in 100 of 100, with ‖s − s†‖ ≈ 4e-16. They are rejected with "`s` must be hermitian", and neither the message nor the docstring said that `Hermitian(s)`, which is its own adjoint, passes the check.

**Fix.** The exact check is kept (decided at T12). The messages and the `uniTEMPO` docstring now name the remedy:
```julia
    @assert s' == s "`s` must be hermitian (s' == s). If it is hermitian up to rounding, pass Hermitian(s)."
```
and, in the list form, "All coupling operators must be hermitian (s' == s). If one is hermitian up to rounding, pass Hermitian(s)." `exact_gaussian_influence` (`:596`) is unchanged: it requires a diagonal `s`.

## B19: `uniTEMPO` with an `ftype` other than `Float64` cannot finish (minor)
Found in T13 (`test(T13): uniTEMPO input forms and options`; K9 of `test_plan.md`). Status: open, issue #8.

**Problem.** `get_boundaries_uniTEMPO` (`src/unitempo_base.jl:173–178`) sends `Float64` to the default eigensolver backend and every other `ftype` to `EigsolveGeneric()`, which is declared in `src/UniformTEMPO.jl:18` but has no method, in `src/` or in the extensions. `uniTEMPO` runs the whole compression and fails at the last step:
```julia
uniTEMPO([1 0; 0 -1], 0.1, α, 1e-6; ftype=Float32)
# MethodError: no method matching get_boundaries_uniTEMPO(::Matrix{ComplexF32}, ::Type{Float32}, ::UniformTEMPO.EigsolveGeneric)
```
**Fix.** None yet. Which types `ftype` should support, and what `EigsolveGeneric` should do, is asked in issue #8. Delegating it to the KrylovKit backend lets `Float32` finish (path values within about 6e-4 over 400 steps; tried in a scratch copy only). T13 tests `ftype = Float64` only. The `ftype` line of the docstring, added in B01, may need revising once the issue is settled.

## B20: `uniTEMPO` crashes for a coupling operator proportional to the identity (minor)
Found in T13 (`test(T13): uniTEMPO input forms and options`; K10). Status: fixed in T13.

**Problem.** `degeneracy_filter` (`src/unitempo_base.jl:151`) rounds to `-log10(eps · max|s_vals|) - 3` digits, which is infinite when all values are zero. For `s ∝ 1`, or `s = 0`, all eigenvalue differences vanish, and `uniTEMPO` throws `InexactError: round(Int64, Inf, …)` instead of returning the trivial process tensor.

**Fix.**
```julia
    scale = maximum(abs, s_vals)
    digits = scale == 0 ? 0 : max(0, trunc(Int, -log10(eps(eltype(s_vals)) * scale)) - 3) # all values zero: nothing to round
```
`uniTEMPO` now returns the trivial process tensor (bond dimension 1, every path value 1) for `s = 0`, `1` and `2·1`.

## B21: `uniTEMPO` throws a plain string at `max_rank`, and `UndefVarError` for an unknown truncation scheme (minor)
Found in T13 (`test(T13): uniTEMPO input forms and options`; K16 and K17). Status: fixed in T13.

**Problem.** Both `uniTEMPO` methods throw `"Algorithm reached bond dimension limit …"` as a `String` (`src/unitempo_base.jl:372, 510`), so `@test_throws ErrorException` cannot catch it (a match on the message still can). `new_rank` (`src/uniform_process_tensors.jl:909`) ends with `throw(UndefVarError(truncation))`, so `truncation = :foo` reports "`foo` not defined".

**Fix.**
```julia
            error("Algorithm reached bond dimension limit $(max_rank).")          # both uniTEMPO methods
    throw(ArgumentError("Unknown truncation scheme $truncation, use :rel or :abs."))   # new_rank
```

## B22: The `uniTEMPO` docstring omits the truncation criteria and the cost of `cap_rank` and `svd_filtering_tol` (minor)
Found in T13 (`test(T13): uniTEMPO input forms and options`; C4 and C5). Status: fixed in T13.

**Problem.** The docstrings of `uniTEMPO` and `new_rank` did not say what `tol` cuts: with `:rel` the singular values kept sum to 1 − tol of the total; with `:abs` those with sᵢ/s₁ > tol are kept, a relative cut despite the name. They did not say that `cap_rank` silently overrides `tol` while `max_rank` throws. Nothing said that `svd_filtering_tol` must be well below `tol`: at tol = 1e-9, `svd_filtering_tol` = 1e-9 or 1e-8 raises the bond dimension from 18 to 68 or 657, and the path error from 4e-9 to 2e-7 or 1e-6.

**Fix.** The docstrings now state both criteria, that `tol` is not the error of the result, how `cap_rank` and `max_rank` differ, and that `svd_filtering_tol` should be well below `tol` (for example `tol / 10`). The name `:abs` is kept, since `examples/` use it.

## B23: A bath correlation matrix of the wrong size fails inside `find_nc` with a `DimensionMismatch` (minor)
Found in T14 (`test(T14): uniTEMPO with commuting coupling operators`). Status: fixed in T14.

**Problem.** In the list form of `uniTEMPO`, the size check came after the memory-cutoff search (`src/unitempo_base.jl:458`), and it compared only `size(η, 2)` with the number of operators:
```julia
    @assert length(s_ops) == size(η, 2) "Number of coupling operators and size of bath correlation functions must match."
```
With the default `auto_nc = true`, two operators with a 1 × 1 or 3 × 3 correlation matrix, or a precomputed η of size n × 1 × 1, failed first in `find_nc` with "DimensionMismatch: second dimension of A, 1, does not match length of x, 2". The intended message was reached only with `auto_nc = false`.

**Fix.** The check runs right after the loop over the operators, on both dimensions and for both forms of `bcf`; the old assertion is removed:
```julia
    bcf_size = typeof(bcf) <: Array ? (size(bcf, 2), size(bcf, 3)) : size(bcf(0))
    @assert bcf_size == (length(s_ops), length(s_ops)) "Number of coupling operators and size of bath correlation functions must match."
```

## B24: `+` returns the smaller time step when it combines Δt with 2Δt (major)
Found in T21 (`test(T21): two independent baths`; K8 of `test_plan.md`). Status: fixed after T21 (`fix(B24): ...`), agreed with a maintainer; [issue #10](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/10) closed with the fix.

**Problem.** `+` accepts two tensors whose time steps differ by a factor of two (`src/uniform_process_tensors.jl:108`). The tensor with the smaller step then acts once on each side of the other, so the result spans the larger step, but it is returned with the smaller one (`:122`):
```julia
    if b.delta_t ≈ 2 * a.delta_t
        aq_half = a.q
    ...
    return UniformPTMPO(a.s_dim, a.delta_t, q, v_r[:], transpose(v_l[:]))
```
`evolve` and `include_system_hamiltonian` then apply `h_s` over half of each step. On the two-bath example of T21 (σx bath at Δt = 0.05, σz bath at 0.1, `h_s = 0.2σz + 0.4σy`), the Bloch vector is off by 0.32 against the exact two-pseudomode solution; with `delta_t = 0.1` the error is 6.3e-4, the Trotter error at Δt = 0.1. The docstring does not mention the 2Δt case.

**Fix.**
```julia
    if b.delta_t ≈ 2 * a.delta_t
        aq_half = a.q # a acts for one step on each side of b: the result spans b.delta_t
        delta_t = b.delta_t
    else
        @assert a.delta_t ≈ b.delta_t "time steps should be equal"
        delta_t = a.delta_t
        ...
    end
    ...
    return UniformPTMPO(a.s_dim, delta_t, q, v_r[:], transpose(v_l[:]))
```
plus one docstring sentence: the time steps must be equal, or one twice the other, and the result then has the larger step.

**Test.** T21(d) checks the time step of the result in both orders and its dynamics against the exact two-pseudomode solution (error 6.3e-4 ≤ 0.1·Δt²); these were `@test_broken` until the fix.

## B25: `combine_no_trotter` is written for another index order of `q` and fails on every input (major)
Found in T24 (`test(T24): triangular_combine and combine_no_trotter`; K4 of `test_plan.md`). Status: open, [issue #12](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/12); fix proposed, not applied.

**Problem.** `q` is stored as (aux-out, sys-out, aux-in, sys-in), so `size(q, 1)` is the bond dimension and `size(q, 2)` is `s_dim²`. `combine_no_trotter` (`src/uniform_process_tensors.jl:134`) reads them the other way round: it pads each logarithm with an identity of size `s_dim²` instead of the other tensor's bond dimension, and it adds the two generators on different index orders:
```julia
    g1 = reshape(kron(I(size(pt2.q, 2)), log(reshape(pt1.q, size(pt1.q, 1) * size(pt1.q, 2), :))), ...)
```
With unequal bond dimensions it throws a `DimensionMismatch`. With equal ones (χ) it returns `q` of size (χ, s_dim⁴, χ, s_dim⁴) with `v_r` of length χ², which `evolve` rejects ("Initial state has invalid shape"). The function carries `#TODO: test this function`.

**Fix (proposed).** Build log Q₁ ⊗ 1 + 1 ⊗ log Q₂ on the joint index (aux1, aux2, sys), with aux1 fastest as in `+`:
```julia
    χ1, χ2, n = bond_dim(pt1), bond_dim(pt2), pt1.s_dim^2
    g1 = permutedims(reshape(kron(I(χ2), log(reshape(pt1.q, χ1 * n, :))), χ1, n, χ2, χ1, n, χ2), [1, 3, 2, 4, 6, 5])
    g2 = permutedims(reshape(kron(I(χ1), log(reshape(pt2.q, χ2 * n, :))), χ2, n, χ1, χ2, n, χ1), [3, 1, 2, 6, 4, 5])
    q = reshape(exp(reshape(g1 + g2, χ1 * χ2 * n, :)), χ1 * χ2, n, χ1 * χ2, n)
    return UniformPTMPO(pt1.s_dim, pt1.delta_t, q, kron(pt2.v_r, pt1.v_r), transpose(kron(pt2.v_l[:], pt1.v_l[:])))
```
With it, two pseudomode tensors combine into the exact joint propagator (error 5e-14 against the two-mode GKSL dynamics at Δt = 0.2 and 0.1, where `+` is off by 0.031·Δt²). On `uniTEMPO` tensors with `h_s = 0` it removes most of the splitting between the baths (7e-9 and 1e-6 at tol 1e-12 and 1e-10, against 5e-5 for `+`). Results that looked erratic in the probes (8e-4 in some runs) came from Julia's matrix `log` (B28), not from the function.

**Test.** T24(b) marks the pseudomode check and the `uniTEMPO` check as `@test_broken`.

## B26: `triangular_combine` and `combine_no_trotter` compare time steps with `==` (minor)
Found in T24 (`test(T24): triangular_combine and combine_no_trotter`; K18 of `test_plan.md`). Status: fixed in T24.

**Problem.** `+` accepts time steps that agree up to rounding (`≈`), but `triangular_combine` (`src/uniform_process_tensors.jl:935`) and `combine_no_trotter` (`:136`) require `==`. A step changed with `^` differs by rounding: `uniTEMPO(σz, 0.1, α, tol)^3` has `delta_t = 0.30000000000000004`, so both reject it against a tensor built at 0.3, while `+` combines them.
```julia
    @assert pt1.delta_t == pt2.delta_t "time steps should be equal"
```
**Fix.** `@assert pt1.delta_t ≈ pt2.delta_t "time steps should be equal"` in both (the same message as `+`; `combine_no_trotter` said "Time steps are not equal.").

**Test.** T24(c): `triangular_combine` accepts the two steps and returns 0.3; `combine_no_trotter` stays `@test_broken` because of B25. Different steps (0.3 and 0.2) are rejected by both with the message of `+`.

## B27: The canonical form iterates to its cap of 10⁴ steps at large bond dimensions (major)
Found in T24 (`test(T24): triangular_combine and combine_no_trotter`). Status: open, [issue #11](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/11); fix proposed, not applied.

**Problem.** `left_orthogonalize` and `right_orthogonalize` (`src/uniform_MPS.jl:22, 55`) iterate until the measure `maximum(abs.(r' * r / tr(r' * r) * size(r, 2) - I))` falls below a fixed `tol = 1e-14`:
```julia
    while convergence > tol
```
Rounding puts a floor under that measure which grows with the bond dimension χ. On `uniTEMPO(σx, 0.1, α, 1e-12) + uniTEMPO(σz, 0.1, α, 1e-12)` (the two baths of T21, χ = 676) the floor sits right at the threshold and varies between runs: 1.5e-14 in one run (two builds, identical traces), 0.9–1.1e-14 in another (below 1e-14 at step 91). When it stays above, the loop runs to `maxIter = 1e4` at 0.67 s per QR step, about two hours per side, so `UniformTEMPO.truncate(pt, 1e-8)` takes about four hours before warning "left decomposition has not converged" (this stopped the first T24 run). At χ = 441 the measure reaches 8e-15 in 129 steps (30 s per side). B14 is a different failure: there the measure stalls at 0.11.

**Fix (proposed).** Scale the threshold with the bond dimension in both functions, so that it stays above the rounding floor:
```julia
    while convergence > max(tol, size(x, 1) * eps(real(eltype(x))))
```
(1.5e-13 at χ = 676; unchanged at 1e-14 for χ ≤ 45). Checked on a scratch copy: `truncate(pt, 1e-8)` at χ = 676 then finishes in 156 s. A criterion that stops when the measure no longer decreases would also work.

**Test.** T24 compares `triangular_combine` with `truncate` on the docs example (χ = 100) instead of the χ = 676 tensor.

## B28: Julia's matrix `log` returns wrong results at random for matrices larger than 64 × 64 (major, external)
Found in T24 (`test(T24): triangular_combine and combine_no_trotter`). Status: open, outside the package, tracked upstream in LinearAlgebra.jl #1803 (no issue here, user's decision); no change to `src/`.

**Problem.** In Julia 1.11.7 (and 1.12.0: 2 of 300 calls), `log(Q)` of a dense complex matrix larger than 64 × 64 goes through the blocked square root `_sqrt_quasitriu!` (`stdlib/v1.11/LinearAlgebra/src/triangular.jl:2458`), which reads entries below the diagonal of a copy that are never initialised. On a 76 × 76 `uniTEMPO` tensor matrix (`reshape(pt.q, χ * s_dim², :)`, χ = 19) 1–3 % of the calls return a wrong logarithm, with relative error ‖exp(log Q) − Q‖/‖Q‖ = 0.41, with 16 BLAS threads or one; `sqrt(Q)` and `Q^0.5` (used by `+` and `^`) are not affected. Fixed upstream in [LinearAlgebra.jl #1803](https://github.com/JuliaLang/LinearAlgebra.jl/pull/1803) (merged 2026-10-27; backports to the 1.13 and 1.14 lines, and to 1.10 in [julia #64373](https://github.com/JuliaLang/julia/pull/64373), which reports the same 0.41 for dense matrices larger than 64 on 1.10.10); no 1.11 or 1.12 backport was listed.

**Affected in the package.** The two functions that take a matrix logarithm of `q`: `combine_no_trotter` (`src/uniform_process_tensors.jl:139–140`) and `two_point_correlations_fourier_schur` (`:696`), whenever χ·s_dim² > 64. The docs CI runs Julia 1.10.

**Test.** T24(b) keeps its `uniTEMPO` check at χ·s_dim² = 56. T25 (`two_point_correlations_fourier_schur`) will need the same care.

**Docs.** The installation notes should recommend a Julia release that includes the fix (`test_plan.md` §8.6).

## B29: The ITensors extension `@eval`s into UniformTEMPO from `__init__`, breaking downstream precompilation (minor)
Found in T26 (`test(T26): ITensors export`; K14 of `test_plan.md`). Status: open, [issue #13](https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/13); fix proposed, not applied (user's decision).

**Problem.** `UniTEMPOITensorsExt.__init__` (`ext/UniTEMPOITensorsExt.jl:36–41`) evaluates `const UniformPTMPOITensor = …` and `export UniformPTMPOITensor` into `UniformTEMPO`:
```julia
function __init__()
    @eval UniformTEMPO begin
        const UniformPTMPOITensor = $(UniTEMPOITensorsExt.UniformPTMPOITensor)
        export UniformPTMPOITensor
    end
end
```
When a package that uses both UniformTEMPO and ITensors is precompiled, `UniformTEMPO` is closed, and loading the extension fails with `InitError: Evaluation into the closed module UniformTEMPO breaks incremental compilation` (checked with a throwaway package in the scratchpad). Scripts and the REPL are not affected, and the downstream package works at run time.

**Fix (proposed).** Define `struct UniformPTMPOITensor{T}` (fields `s_dim`, `delta_t`, `q`, `v_l`, `v_r`, `cmb::T`) and its export in `src/`; the extension builds it with `T = ITensor` and `__init__` is removed.

**Test.** T26(a) marks `parentmodule(UniformTEMPO.UniformPTMPOITensor) === UniformTEMPO` as `@test_broken`.

## B30: The `UniformPTMPOITensor` docstring converts to Hilbert space with `cmb` instead of `cmb'` (minor)
Found in T26 (`test(T26): ITensors export`). Status: fixed in T26.

**Problem.** The docstring (`ext/UniTEMPOITensorsExt.jl:12`) gave `q_hilbert_space = pt.q * pt.cmb * pt.cmb`. The second `cmb` contracts the `Site+` and `Site-` indices of the first and restores the Liouville index, so the result is `q` again; `examples/itensors_export.jl` uses `pt.cmb'`, which converts the primed output index.

**Fix.** The docstring reads `pt.q * pt.cmb * pt.cmb'`, with a note on the prime.

**Test.** T26(c) evolves five steps with `pti.q * pti.cmb * pti.cmb'` against `evolve`.

## B31: The correlation-function docstrings mix absolute times and intervals and omit the Fourier convention (minor)
Found in the D5 review before T18 (`test_plan.md` D5; commit `fix(D5): one Fourier convention and interval notation for the correlation functions`). Status: fixed in that commit.

**Problem.** The docstrings of the correlation functions in `src/uniform_process_tensors.jl` wrote the three- and four-point functions with absolute times, e.g. `R(t, τ) = ⟨o_4(t)o_3(τ+T)o_2(τ)o_1(0)⟩` "at ω_34 (t)", while the code transforms over the intervals between operators. They did not state the sign of the half-sided transform (the examples pass `−ω`, `examples/spin_boson_fdt.jl:24`: "check that sign is correct"), the Lorentzian form of each mode, the valid band `|ω| < π/Δt`, or the pole at ω = 0. The stationary `two_point_correlations` listed a time-dependent `h_s`, which it does not accept.

**Fix.** All docstrings use intervals, `t_ij` between `o_i` and `o_j`, with `ω_ij` conjugate to it (the existing names `ω_12`, `ω_23`, `ω_34` already follow this). `two_point_correlations_fourier` states the convention for all routines, `C(ω) = ∫₀^∞ dt e^{+iωt} c(t) = −Σ_k a_k/(iω + γ_k)`, and the others refer to it. The three- and four-point docstrings state the axis order (rows `ω_23`/`ω_34`, columns `ω_12`). Checked against the exact resolvent `−(𝓛 + iω)⁻¹` of a GKSL pseudomode tensor: all routines agree to 1e-13 (after B32).

## B32: `two_point_correlations_fourier_schur` transforms with e^{−iωt}, the other routines with e^{+iωt} (minor)
Found in the D5 review before T18 (`test_plan.md` D5; commit `fix(D5): one Fourier convention and interval notation for the correlation functions`). Status: fixed in that commit.

**Problem.** At `src/uniform_process_tensors.jl:704` (before the fix) the Schur variant solved with `−T + iω`, i.e. `(−L + iω)⁻¹ = ∫₀^∞ dt e^{−iωt} e^{Lt}`, while its docstring says "Same as `two_point_correlations_fourier`", which uses `−1/(iω + γ_k)`, i.e. e^{+iωt}:
```julia
c1[i] = transpose(ad) * (UpperTriangular(-T + im * ω[i] * I) \ sd)
```
Against the exact resolvent it matched only at −ω (relative error 1.8 at +ω, 6e-14 at −ω).

**Fix.**
```julia
c1[i] = transpose(ad) * (UpperTriangular(-T - im * ω[i] * I) \ sd)
```
Now 8e-14 at +ω. The function is not exported; T25 compares it with `two_point_correlations_fourier`.

## B33: The three- and four-point Fourier functions fail for the default `h_s = nothing` (minor)
Found in T20 (`test(T20): three- and four-point Fourier correlations`). Status: fixed in T20.

**Problem.** `four_point_correlations_fourier` (`src/uniform_process_tensors.jl:796`) checked the Hamiltonian with
```julia
@assert size(h_s) == (pt.s_dim, pt.s_dim) "Hamiltonian has invalid shape."
```
and `size(nothing)` throws a `MethodError`, so both functions (the three-point one calls the four-point one) worked only with `h_s` passed explicitly, as the example always does.

**Fix.**
```julia
@assert isnothing(h_s) || size(h_s) == (pt.s_dim, pt.s_dim) "Hamiltonian has invalid shape."
```
**Test.** T20: the default call equals the call with `h_s = zeros(2, 2)`, and the three-point default call runs.

## B34: The four-point function requires frequency grids of equal length because of a transposed allocation (minor)
Found in T20 (`test(T20): three- and four-point Fourier correlations`). Status: fixed in T20.

**Problem.** The result was allocated as `C = zeros(eltype(pt), size(ω_12, 1), size(ω_34, 1))` (`src/uniform_process_tensors.jl:826`), while `BLAS.geru!(α, D2[k2, :], D1[k1, :], C)` adds `α D2[k2, :] D1[k1, :]ᵀ` and so needs `(length(ω_34), length(ω_12))`, the documented order (rows `ω_34`, columns `ω_12`). An assert and the docstrings required equal lengths instead.

**Fix.** `C = zeros(eltype(pt), size(ω_34, 1), size(ω_12, 1))`; the assert and the docstring sentence are removed (the docstrings now say the grids may differ in length).

**Test.** T20: a 15-point `ω_34` gives rows 1:15 and a 7-point `ω_12` columns 3:9 of the full result.

## B35: `examples/spin_boson_fdt.jl` checks the fluctuation–dissipation theorem at −ω (minor)
Found in T23 (`test(T23): fluctuation–dissipation theorem for a thermal Ohmic bath`). Status: open, to be fixed on the docs branch (`examples/` is out of scope here, `test_plan.md` §8.6).

**Problem.** The example evaluates both sides at `-ω_eval`, with a comment that the sign may have changed in the core functions (`examples/spin_boson_fdt.jl:24–25`):
```julia
χ = susceptibility(MyPT, S, S, -ω_eval; h_s = H_sys) # susceptibility (check that sign is correct, ...)
Sₛ = 2 * real.(two_point_correlations_fourier(MyPT, S, S, -ω_eval; h_s = H_sys)) # power spectral density
```
In the package convention `C(ω) = ∫₀^∞ dt e^{+iωt} c(t)` (documented in D5) the theorem reads `2 Re C(ω) = 2(n_B(ω) + 1) Im χ(ω)` at +ω (derived in T23). At −ω the two sides plotted by the example differ by ~5 (max S ≈ 4.6); at +ω they agree to 3e-5.

**Fix (proposed).** Evaluate at `ω_eval` and drop the comment:
```julia
χ = susceptibility(MyPT, S, S, ω_eval; h_s = H_sys)
Sₛ = 2 * real.(two_point_correlations_fourier(MyPT, S, S, ω_eval; h_s = H_sys))
```
