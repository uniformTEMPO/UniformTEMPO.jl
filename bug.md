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
