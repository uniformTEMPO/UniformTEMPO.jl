# Convergence routines: design and plan

Branch `feature/1-convergence`, issue #1. This file specifies the convergence routines: the principles they rest on (§2), the decisions taken (§3), the design (§4), the changes outside the module (§5), the findings (§6), what is left for later (§7) and the implementation steps (§8). §9 summarises the prior art.

The first implementation in `src/convergence/convergence.jl` and `examples/convergence_test.jl` is an early, non-binding starting point. It is replaced (D11), not adapted.

## 1. Goal

A quick way to compute an observable over a grid of Trotter steps Δt × SVD tolerances `tol`, for a model given exactly as to `uniTEMPO`:
- `max_rank` bounds the memory of each cell. A cell that reaches it is recorded, and the run goes on.
- The results are written to file after every cell, atomically, so an expensive run (HPC, overnight) can be resumed.
- Process tensors can be saved, to evaluate another observable later or to reuse the one judged converged.

The routine returns data, not a verdict. There is no consensus on how a convergence test should be presented: OQuPy (§9) overlays curves and judges them by eye. Presentation and error estimates can come later, as separate functions.

## 2. Principles

- **P1. Converge an observable, not the process tensor.** The user computes the quantity of interest from the process tensor; χ and the singular values are diagnostics.
- **P2. Comparing values across Δt is the user's choice.** The observable is the user's function, and the routine stores what it returns. To compare cells entry by entry, it must be evaluated on times or frequencies every Δt of the run can represent (times that are multiples of every Δt; |ω| < π/Δt); the docstring says how (`n = round(Int, t / pt.delta_t)`). The example only shows how to compute a run: it stores each cell on its own time axis 0:Δt:t_max and overlays the curves, with no convergence criterion.
- **P3. The evaluator has an error floor.** `steadystate` starts its Krylov solve from a random vector (~1e-10 between calls); the Fourier functions are poorly conditioned at large χ; the matrix `log` above 64 × 64 is wrong on Julia 1.11–1.12 (LinearAlgebra.jl #1803). Documented, not enforced.
- **P4. The grid is Δt × `tol`.** `n_c` is set automatically (`auto_nc`). Every other `uniTEMPO` keyword is fixed for the run and recorded. `max_rank` is the resource guard. `cap_rank` truncates without error control: discouraged, and recorded when used.
- **P5. Δt and `tol` are coupled.** Halving Δt doubles the number of memory steps, so `tol` must shrink with Δt; at fixed `tol` the error eventually grows as Δt shrinks (K19 on `test/2-scipost`; the same lesson in OQuPy, §9). The converged cells form a diagonal valley toward small Δt and small `tol`, so a grid must reach small `tol` at small Δt.
- **P6. Limits are data.** A cell that reaches `max_rank`, or for which no memory cutoff is found below the `n_c` cap, is recorded and the run goes on. An interrupt, or any other error, stops the run.
- **P7. The result is the grid with its evidence**: inputs, axes, and per cell the value, χ, runtime and outcome. No verdict.
- **P8. One call, written like a single `uniTEMPO` call.** Same arguments in the same order, with Δt and `tol` replaced by vectors.
- **P9. Files are safe.** Every write is atomic; calling the same run again resumes it; process tensors are saved only on request, each one with everything needed to use it on its own.
- **P10. Light, made of small pieces, in the package's conventions** (argument names and order of `uniTEMPO`, χ for the bond dimension, docstring style).

## 3. Decisions

| ID | Decision | Status |
|---|---|---|
| D1 | A grid over Δt × `tol` that returns data, no verdict (P7). An adaptive routine may come later. | decided |
| D2 | The call mirrors `uniTEMPO` (P8). Name: `convergence_run`. | decided |
| D3 | Saving process tensors is optional and off by default. Format JLD2, process tensor stored as `UniformPTMPO` (loading it needs `using UniformTEMPO`). | decided |
| D4 | The bath is described by the user in a `Dict` (`model`). The `bcf` function itself is never stored. | decided |
| D5 | `n_c` is automatic and not recorded. `UniformPTMPO` is unchanged. Whether to record it is asked on #1 (https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/1#issuecomment-7581575448). | decided |
| D6 | Results are always written to file, atomically. A run is resumed by calling it again. | decided |
| D7 | Folder, files and struct of a run as in §4.2–4.4. | decided |
| D8 | The two limits get their own exception types in `src/` (§4.7). A cell that hits either is recorded; every other error stops the run. | decided |
| D9 | After a limit, the rest of the row is skipped. `tols` must run from loose to tight, and this is checked. | decided |
| D10 | JLD2 is a hard dependency. It adds about 8 small packages; its other dependencies are already in the tree. | decided |
| D11 | The existing module and example are replaced, not adapted. | decided |
| D12 | On resume, the observable is re-evaluated on one finished cell and compared with the stored value (§4.6). | decided |
| D13 | Provenance: versions, threads, date and machine always; host name, user name, absolute paths and scheduler variables only on request (§4.8). | decided |
| D14 | Warnings raised in a cell are not captured, for now. With the defaults (`auto_nc = true`, a function `bcf`) `uniTEMPO` raises none (§7). | decided |
| D15 | A single job fills a run. Parallel runs are left for later (§7). | decided |
| D16 | Tests are written after `test/2-scipost` is merged into `main` and `main` into this branch: new test layout, fixed `uniTEMPO`. | decided |
| D17 | Cells without a value hold `missing`; the `status` matrix says why. | decided |
| D18 | The routines live in the submodule `UniformTEMPO.Convergence`, with its own `export` list: `using UniformTEMPO.Convergence`. | decided |
| D19 | Only what `src/` implements and tests: `bcf` is a function, scalar for one coupling operator or matrix-valued for several, as for `uniTEMPO`. Precomputed arrays are rejected (§4.9). No new input forms. | decided |

## 4. Design

### 4.1 Call

```julia
using UniformTEMPO, UniformTEMPO.Convergence

conv = convergence_run(s, delta_ts, bcf, tols; name = "spin_boson_alpha02", path = pwd(),
                      model = Dict("spectral_density" => "ohmic", "α" => 0.2, "ω_c" => 5, "β" => 1),
                      value_name = "sz", save_pts = false, max_rank = 200) do pt
    # observable of the process tensor (P2)
end
```

- `s`, `bcf` and the `uniTEMPO` keywords exactly as for `uniTEMPO`; `delta_ts` and `tols` are vectors. `name` is required, so two runs never share a default folder.
- `tols` from loose to tight (checked, D9). `delta_ts` in any order; from large to small runs the cheap cells first.
- The observable returns a number or an array of numbers (needed for the check of §4.6).

Other functions:
- A new observable on the same grid: the same call with a new `value_name`. Saved process tensors are loaded, the others recomputed; the cells known to hit a limit are skipped.
- `convergence_run(conv::ConvergenceRun; value_name) do pt ... end` (S3): a new observable on the saved process tensors of a run, without `s`, `bcf` and the keywords; `uniTEMPO` is not called. The record is read again from `conv.path`, so a stale `conv` is fine. Cells without a saved process tensor stay `missing`; calling again continues an interrupted call; an observable that already has values is first checked on the saved cell with the smallest χ (`rtol = 1e-6`).
- `load_convergence_run(path) -> ConvergenceRun`.
- `load_pt(run, j, k) -> UniformPTMPO`, to reuse a saved process tensor.

### 4.2 Folder

```
<path>/<name>/
├── run.jld2            # the whole run except the process tensors; rewritten after every cell: it is the checkpoint
└── pts/                # only with save_pts = true
    ├── pt_1_1.jld2     # one process tensor per cell (row j = Δt, column k = tol)
    └── ...
```

### 4.3 Files

- **`run.jld2`** holds plain Julia data (arrays, `Dict`s, strings, symbols), under the keys `format` (= 1), `s`, `delta_ts`, `tols`, `kwargs`, `model`, `save_pts`, `status`, `bond_dims`, `runtimes`, `values` (one matrix per observable) and `calls` (the provenance of every call, with its `kind`, new or resume, and its `value_name`). It opens with JLD2 alone, without UniformTEMPO.
- **`pts/pt_j_k.jld2`** holds `format`, `pt` (a `UniformPTMPO`), `delta_t`, `tol`, `s`, `kwargs`, `model` and `call` (the provenance of the call that computed it). A process tensor copied elsewhere still carries its description.
- **Every write is atomic**: the file is written to a temporary file in the same folder and then renamed over the old one with `Base.Filesystem.rename` (not `mv`, CB05), so a file is never half-written. Leftover `.tmp` files are removed when a run is continued.

### 4.4 Struct

```julia
struct ConvergenceRun
    path::String                                # run folder
    s                                           # coupling operator(s)
    delta_ts::Vector{Float64}                   # rows
    tols::Vector{Float64}                       # columns, loose → tight
    kwargs::Dict{Symbol,Any}                    # uniTEMPO keywords, max_rank included
    model::Dict{String,Any}                     # the user's description of the bath
    save_pts::Bool                              # process tensors saved in pts/
    status::Matrix{Symbol}                      # :pending, :done, :max_rank, :no_nc, :skipped
    bond_dims::Matrix{Union{Int,Missing}}       # χ
    runtimes::Matrix{Union{Float64,Missing}}    # seconds spent in uniTEMPO
    values::Dict{String,Matrix}                 # one matrix per observable; missing where not computed
    calls::Vector{Dict{String,Any}}             # provenance of each call (§4.8)
end
```

The struct is what the functions return. The files store its fields as plain data, so a later change of the struct does not break old files. `Base.show` prints one line, e.g. `ConvergenceRun "spin_boson": 3×4 grid (Δt × tol), 10 done, 2 max_rank; values: sx, sz`. In scripts the result is called `conv`, not `run`, which would hide `Base.run`.

### 4.5 Each cell

1. `uniTEMPO(s, delta_ts[j], bcf, tols[k]; verbose = false, kwargs...)`, with its runtime measured. A `BondDimensionLimitError` sets the status `:max_rank`, a `MemoryCutoffError` sets `:no_nc`, and the rest of the row becomes `:skipped`.
2. With `save_pts = true`, write `pts/pt_j_k.jld2`.
3. Evaluate the observable.
4. Rewrite `run.jld2`. This is the moment the cell counts as done: a crash before it only means the cell is computed again.

An interrupt, or any other error, stops the run; `run.jld2` keeps every finished cell.

### 4.6 Resume and its check

Calling `convergence_run` again with the same `path` and `name` loads `run.jld2`. If `s`, `delta_ts`, `tols`, the keywords or `model` differ, it stops with an error. Otherwise it continues with the cells that are `:pending`, or done but without a value for this `value_name`.

Before continuing (D12), it takes the finished cell with the shortest runtime, always recomputes it (also when its process tensor is saved), checks that its bond dimension equals the record and, if the observable has a stored value there, compares it: `isapprox(v, v_stored; rtol = 1e-6)`. That tolerance is far above the reproducibility of `uniTEMPO` and the ~1e-10 noise of `steadystate`, and far below a mix-up. A mismatch stops the run with the cell and the difference. Recomputing catches a changed `bcf`, which nothing else can (D4), also for a new `value_name`. It costs one cell, the cheapest one.

### 4.7 Exceptions (in `src/`)

```julia
struct BondDimensionLimitError <: Exception
    max_rank::Int
end
Base.showerror(io::IO, e::BondDimensionLimitError) = print(io, "Algorithm reached bond dimension limit $(e.max_rank).")

struct MemoryCutoffError <: Exception
    n_c::Int
end
Base.showerror(io::IO, e::MemoryCutoffError) = print(io, "Could not find a memory cutoff within the maximum limit $(e.n_c). Consider increasing n_c or lowering the tolerance. Your bath correlation function may decay too slowly.")
```

Thrown in `src/unitempo_base.jl` where a string (`:372`, `:510`) and a generic `ErrorException` (`:272`) are thrown today, with the same messages.

### 4.8 Provenance (D13)

Recorded for each call (new run, resume, new observable):
- **always:** date and time; Julia, UniformTEMPO and JLD2 versions; Julia and BLAS threads, BLAS configuration, the threading variables (`JULIA_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`); `Sys.MACHINE`, CPU name, CPU threads, total memory.
- **only with `record_host = true`:** host name, user name, absolute paths (run folder, active project), scheduler variables (`SLURM_*`, `PBS_JOBID`, `LSB_JOBID`). Absolute paths are on this side because they contain the user name.

### 4.9 Bath correlation function (D19)

- A function: scalar for one coupling operator, matrix-valued for several, exactly as for `uniTEMPO` (checked in S3 with two coupling operators against direct `uniTEMPO` calls).
- A matrix of functions is not accepted by `uniTEMPO` either (it is an `Array`, taken as η); the docstring gives the wrapper `t -> map(c -> c(t), cs)`. Issue #15 tracks it.
- `uniTEMPO` reads a precomputed array as η at one Δt (at Δt/2 for non-commuting coupling operators, `src/unitempo_base.jl:437`), so one array cannot serve a grid over Δt. An array is rejected with a message that says so. Accepting one array per Δt would be a new input form, left for later (§7).

## 5. Changes outside the module

- `src/unitempo_base.jl`: the exception types of §4.7 (CB03); `println` at `:388` gated by `verbose` (CB02). The keyword `verbose` of `uniTEMPO`, already on this branch, stays.
- `src/UniformTEMPO.jl`: `include` of the module, as now.
- **Merge with `test/2-scipost`** (after it is merged into `main`):
  - `src/unitempo_base.jl` `:392`, `:530` (the `max_rank` throws) and the `max_rank` line of the `uniTEMPO` docstring were also changed there (`error(...)`, T13): resolve in favour of S1, keeping the docstring wording of `test/2-scipost` with the exception name.
  - T13 (`test/unitempo/t13_unitempo_options.jl:58–59`) asserts `@test_throws ErrorException("Algorithm reached bond dimension limit 5.")`; it becomes `@test_throws UniformTEMPO.BondDimensionLimitError(5) ...` (approved). `:65` (`@test_throws "Could not find a memory cutoff"`) passes unchanged.
  - `Project.toml`: both branches append at the end (`[compat]` here, `[extras]`/`[targets]` there).
- `Project.toml`: JLD2 stays a dependency, with its `[compat]` entry. `Dates` stays; `Printf` and `UUIDs` stay only if the new module uses them. The `[compat]` entries of the stdlibs are removed (CB01).

## 6. Findings

IDs `CB01`, `CB02`, … (convergence branch), separate from the `B` numbers of `bug.md` on `test/2-scipost`.

- **CB01 (minor), fixed in S1.** `Project.toml` sets `[compat]` `Dates`, `Printf`, `UUIDs = "1.11.0"`, which most likely excludes Julia 1.10, used by the docs CI. Fix: remove the stdlib entries.
- **CB02 (minor), fixed in S1.** `src/unitempo_base.jl:388` prints "bond dimension 1 (trivial influence functional)" even with `verbose = false`; the same print at `:577` is gated. Fix: `verbose && println(...)`.
- **CB03 (minor), fixed in S1.** `uniTEMPO` throws a string when `max_rank` is reached (`:372`, `:510`) and a generic `ErrorException` when no memory cutoff is found (`:272`), so a caller cannot tell a limit from a bug. Fix: the exception types of §4.7, unexported (`UniformTEMPO.BondDimensionLimitError`, `UniformTEMPO.MemoryCutoffError`), with the same messages; the `uniTEMPO` docstring names them. On `test/2-scipost` the string had become `error(...)` (T13); see §5 for the merge.
- **CB04 (minor), kept as is (user's decision: a matter of wording).** The message of `MemoryCutoffError` advises "lowering the tolerance". `find_nc` stops at the first lag whose rank is 1 at `tol`, so a shorter memory cutoff needs a larger `tol`; the message reads right if "tolerance" means the accuracy demanded.

- **CB05 (minor), fixed in S2.** The first `convergence.jl` saved "atomically" with `mv(tmp, dest; force = true)`. On Julia 1.10 and 1.11, `mv` with `force` deletes `dest` before renaming (`base/file.jl:426–429` in 1.11.7); only 1.12 renames first. A job killed between the two steps lost its file. Fix: `Base.Filesystem.rename(tmp, dest)`, one POSIX rename (an internal function of Base, present in 1.10–1.12), with `tmp` in the same folder.

## 7. Left for later

- Recording `n_c` per cell (D5, question on #1).
- Capturing the warnings of each cell (D14): a small logger type; useful only with `auto_nc = false` or array inputs.
- Precomputed bcf arrays, one per Δt (D19).
- A matrix of functions as `bcf`, once `uniTEMPO` accepts it (#15).
- Parallel runs (D15): two jobs cannot fill the same folder. For now, one folder per job, e.g. one per Δt.
- Presentation (overlays, a heatmap of the distance to the finest cell, a map of χ) and error estimates (Richardson extrapolation).
- A first guess of the grid, e.g. from OQuPy's heuristic `epsrel = tolerance · 10^(−log₄ dkmax)` (§9).

## 8. Implementation steps

Each step is proposed, implemented, run, presented and committed on its own (`CLAUDE.md`).

- **S1.** Prerequisites in `src/` and `Project.toml`: CB01, CB02, CB03. Done.
- **S2.** The module: `ConvergenceRun`, atomic files, provenance, `convergence_run` (new run, resume and its check), `load_convergence_run`, `load_pt`. Done.
- **S3.** `convergence_run(conv; value_name)`: a new observable on saved process tensors. Done.
- **S4.** `examples/convergence_test.jl` rewritten. Done (with S2).
- **S5.** Docstrings. A documentation page follows on the docs branch.
- **S6.** Tests, after the merge of D16.

## 9. Prior art: OQuPy

OQuPy has three computational parameters: the time step `dt`, the memory cutoff `tcut` and the SVD cutoff `epsrel`.
- `guess_tempo_parameters` estimates them from a target tolerance: `dt` and `tcut` from the integral of |C(t)| and the largest system frequency, and `epsrel = tolerance · 10^(−log₄ dkmax)`, tightening with the number of memory steps. It always warns that convergence is not guaranteed and must be checked by varying the parameters, and it does not estimate the Trotter error.
- The tutorial fixes `tcut` first, then converges `dt` and `epsrel` together: halving `dt` at fixed `epsrel` "doesn't look good!", lowering `epsrel` along with it "looks far better". In uniTEMPO the first step is automatic (`auto_nc`), which leaves the grid Δt × `tol`.
- Convergence is presented as overlaid curves of ⟨σ_z⟩(t) over the whole time window, judged by eye; the tutorial asks to check every independent component of ρ. No numeric criterion, no table.
- Cost: O(N χ³ d⁶ K_max) with K_max = tcut/dt. PT-TEMPO can become unstable at very small `epsrel`.

Sources:
- OQuPy, Computational parameters tutorial: https://oqupy.readthedocs.io/en/latest/pages/tutorials/parameters.html
- OQuPy source, `oqupy.tempo` (`guess_tempo_parameters`): https://oqupy.readthedocs.io/en/latest/_modules/oqupy/tempo.html
- OQuPy paper: arXiv:2406.16650, https://arxiv.org/abs/2406.16650
