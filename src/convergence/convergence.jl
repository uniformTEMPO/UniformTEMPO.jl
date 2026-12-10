module Convergence
using ..UniformTEMPO
using JLD2
using Dates
using ProgressMeter
using LinearAlgebra

export ConvergenceRun, convergence_run, load_convergence_run, load_pt

const FILE_FORMAT = 1 # version of the layout of run.jld2 and pts/pt_j_k.jld2

"""
    ConvergenceRun

Record of a convergence run: an observable computed with `uniTEMPO` on a grid of Trotter steps `delta_ts` (rows, index `j`) and SVD tolerances `tols` (columns, index `k`, loose to tight). Returned by `convergence_run` and `load_convergence_run`.

# Fields
- `path`, `s`, `kwargs`, `model`, `save_pts`: the run folder, the coupling operator(s), the `uniTEMPO` keywords, the user's description of the bath, and whether the process tensors are saved in `pts/`.
- `status`: `:pending`, `:done`, `:max_rank`, `:no_nc` (no memory cutoff found) or `:skipped` (after a limit in the same row).
- `bond_dims`, `runtimes`: the bond dimension χ and the seconds spent in `uniTEMPO`, for each cell.
- `values`: one matrix per observable name, `missing` where no value was computed.
- `calls`: the provenance of every call that worked on the run.
"""
struct ConvergenceRun
    path::String
    s
    delta_ts::Vector{Float64}
    tols::Vector{Float64}
    kwargs::Dict{Symbol,Any}
    model::Dict{String,Any}
    save_pts::Bool
    status::Matrix{Symbol}
    bond_dims::Matrix{Union{Int,Missing}}
    runtimes::Matrix{Union{Float64,Missing}}
    values::Dict{String,Matrix}
    calls::Vector{Dict{String,Any}}
end

function Base.show(io::IO, run::ConvergenceRun)
    n_j, n_k = size(run.status)
    counts = ["$(count(==(st), run.status)) $(st)" for st in (:done, :max_rank, :no_nc, :skipped, :pending) if st in run.status]
    names = isempty(run.values) ? "none" : join(sort(collect(keys(run.values))), ", ")
    print(io, "ConvergenceRun \"$(basename(run.path))\": $(n_j)×$(n_k) grid (Δt × tol), $(join(counts, ", ")); values: $(names)")
end


"""
    convergence_run(value_func, s, delta_ts, bcf, tols; name, path=pwd(), model=Dict{String,Any}(), value_name="value", save_pts=false, record_host=false, kwargs...)

Compute `value_func(pt)` for `pt = uniTEMPO(s, Δt, bcf, tol; kwargs...)` on the grid `delta_ts` × `tols`, and save it in the folder `<path>/<name>`. The arguments are those of `uniTEMPO`, with Δt and tol replaced by vectors. Returns a `ConvergenceRun`.

The grid is filled row by row (fixed Δt, `tols` from loose to tight). A cell where `uniTEMPO` reaches `max_rank`, or finds no memory cutoff, is recorded (`:max_rank`, `:no_nc`) and the rest of its row is skipped. Any other error, or an interrupt, stops the run.

The record is written atomically to `run.jld2` after every cell. Calling again with the same arguments continues the run; a new `value_name` adds an observable on the same grid (see also `convergence_run(value_func, conv)`). Before continuing, the cheapest finished cell is recomputed and compared with the record, which catches a changed `bcf` or `value_func`.

# Arguments
- `value_func` maps a process tensor to a number or an array of numbers, of the same type in every cell. To compare cells entry by entry, evaluate it at times or frequencies common to every Δt, e.g. `n = round(Int, t / pt.delta_t)`.
- `s` is the coupling operator, or a vector of coupling operators, as for `uniTEMPO`.
- `delta_ts` are the Trotter time steps.
- `bcf` is the bath correlation function, a function of time returning a number (one coupling operator) or a matrix (several). Not a precomputed array (η at one Δt), nor a matrix of functions `cs` (#15): pass `t -> map(c -> c(t), cs)`.
- `tols` are the SVD tolerances, from loose to tight (decreasing).

# Keyword Arguments
- `name` is the name of the run folder (required).
- `path` is the folder where the run folder is created.
- `model` describes the bath for the record, e.g. `Dict("spectral_density" => "ohmic", "α" => 0.2)`; `bcf` itself is not stored.
- `value_name` names the observable in `run.values`.
- `save_pts` if set to true, every process tensor is saved in `pts/pt_j_k.jld2` with its description. Fixed for a run.
- `record_host` if set to true, the provenance also holds the host name, the user name, the paths and the scheduler variables.
- `kwargs...` are passed to `uniTEMPO`, e.g. `max_rank` (recommended: it bounds the memory of each cell). Fixed for a run.

# Example
```
t_eval = 0:0.2:4
conv = convergence_run(σx, [0.2, 0.1, 0.05], bcf, [1e-4, 1e-6, 1e-8]; name="spin_boson", value_name="sz", max_rank=200) do pt
    ρ_t = evolve(pt, ρ_0, round(Int, last(t_eval) / pt.delta_t); h_s=σz)
    stride = round(Int, step(t_eval) / pt.delta_t)
    return [real(tr(σz * ρ)) for ρ in ρ_t[1:stride:end]]
end
```
"""
function convergence_run(value_func::Function, s::Union{AbstractMatrix{<:Number},AbstractVector}, delta_ts::AbstractVector{<:Real}, bcf, tols::AbstractVector{<:Real}; name::AbstractString, path::AbstractString=pwd(), model::AbstractDict=Dict{String,Any}(), value_name::AbstractString="value", save_pts::Bool=false, record_host::Bool=false, kwargs...)
    @assert bcf isa Function "bcf must be a function of time, returning a number for one coupling operator or a matrix for several, as for uniTEMPO. A precomputed array (η at one time step) or a matrix of functions is not accepted."
    @assert all(delta_ts .> 0) && all(tols .> 0) "Time steps and tolerances must be positive."
    @assert issorted(tols; rev=true) "tols must run from loose to tight (decreasing): the rest of a row is skipped once a cell reaches a limit."
    @assert !isempty(name) "name must not be empty."

    folder = abspath(expanduser(joinpath(path, name)))
    kwargs = Dict{Symbol,Any}(kwargs)
    model = Dict{String,Any}(string(key) => value for (key, value) in model)
    value_name = String(value_name)

    # continue the run saved in `folder`, or start a new one
    if isfile(joinpath(folder, "run.jld2"))
        run = load_convergence_run(folder)
        for (field, value) in (:s => s, :delta_ts => delta_ts, :tols => tols, :kwargs => kwargs, :model => model, :save_pts => save_pts)
            @assert getfield(run, field) == value "The run in $folder was started with a different `$field`. Use another `name` for a different run."
        end
        # files left half-written by an interrupted write
        for dir in (folder, joinpath(folder, "pts")), file in (isdir(dir) ? readdir(dir; join=true) : String[])
            endswith(file, ".tmp") && rm(file)
        end
        check_resume(run, value_func, value_name, bcf)
        kind = "resume"
    else
        @assert !isdir(folder) || isempty(readdir(folder)) "$folder exists but holds no run.jld2: choose another `name` or `path`."
        n_j, n_k = length(delta_ts), length(tols)
        run = ConvergenceRun(folder, s, delta_ts, tols, kwargs, model, save_pts, fill(:pending, n_j, n_k),
            Matrix{Union{Int,Missing}}(missing, n_j, n_k), Matrix{Union{Float64,Missing}}(missing, n_j, n_k), Dict{String,Matrix}(), Dict{String,Any}[])
        kind = "new"
    end

    mkpath(save_pts ? joinpath(folder, "pts") : folder)
    call = provenance(record_host, folder)
    call["kind"] = kind
    call["value_name"] = value_name
    push!(run.calls, call)
    save_run(run)

    n_j, n_k = size(run.status)
    progress = Progress(n_j * n_k; desc="convergence run $(basename(folder)): ")
    for j in 1:n_j
        for k in 1:n_k
            # cells at a limit, skipped after one, or already holding this observable
            if run.status[j, k] in (:max_rank, :no_nc, :skipped) || has_value(run, value_name, j, k)
                next!(progress)
                continue
            end

            # 1. the process tensor: loaded if saved, computed otherwise
            if save_pts && isfile(pt_file(folder, j, k))
                pt, runtime, outcome = load_pt(run, j, k), run.runtimes[j, k], :done
            else
                pt, runtime, outcome = compute_cell(run.s, run.delta_ts[j], bcf, run.tols[k], run.kwargs)
            end

            # 2. a limit: record it and skip the tighter tolerances of this row
            if outcome != :done
                run.status[j, k] = outcome
                replace!(view(run.status, j, k+1:n_k), :pending => :skipped)
                save_run(run)
                next!(progress; step=n_k - k + 1)
                break
            end

            # 3. the process tensor, saved with its description
            if save_pts && !isfile(pt_file(folder, j, k))
                save_atomic(pt_file(folder, j, k); format=FILE_FORMAT, pt, delta_t=run.delta_ts[j], tol=run.tols[k], s=run.s, kwargs=run.kwargs, model=run.model, call)
            end

            # 4. the observable, then the record: the cell counts as done once run.jld2 is written
            set_value!(run, value_name, j, k, value_func(pt))
            run.status[j, k] = :done
            run.bond_dims[j, k] = bond_dim(pt)
            run.runtimes[j, k] = runtime
            save_run(run)
            next!(progress; showvalues=[(:Δt, run.delta_ts[j]), (:tol, run.tols[k]), (:χ, run.bond_dims[j, k])])
        end
    end
    finish!(progress)

    return run
end

"""
    convergence_run(value_func, conv::ConvergenceRun; value_name="value", record_host=false)

Compute a new observable on the saved process tensors of `conv` (`save_pts = true`), without calling `uniTEMPO`: `s`, `bcf` and the keywords are not needed. The record is read again from `conv.path`; cells at a limit stay `missing`; calling again continues an interrupted call. An observable that already has values is first checked on the saved cell with the smallest χ. See `examples/convergence_test.jl`.
"""
function convergence_run(value_func::Function, conv::ConvergenceRun; value_name::AbstractString="value", record_host::Bool=false)
    @assert conv.save_pts "The run in $(conv.path) has no saved process tensors: call convergence_run with the model arguments and a new value_name instead."
    run = load_convergence_run(conv.path)
    value_name = String(value_name)

    # finished cells with a saved process tensor
    cells = [(j, k) for j in axes(run.status, 1) for k in axes(run.status, 2) if run.status[j, k] == :done && isfile(pt_file(run.path, j, k))]

    # an observable that already has values: check that it is the same one
    stored = [(j, k) for (j, k) in cells if has_value(run, value_name, j, k)]
    if !isempty(stored)
        j, k = stored[argmin([run.bond_dims[j, k] for (j, k) in stored])]
        check_value(run, value_func, value_name, load_pt(run, j, k), j, k)
    end

    call = provenance(record_host, run.path)
    call["kind"] = "saved_pts"
    call["value_name"] = value_name
    push!(run.calls, call)
    save_run(run)

    progress = Progress(length(cells); desc="convergence run $(basename(run.path)), saved process tensors: ")
    for (j, k) in cells
        if !has_value(run, value_name, j, k)
            set_value!(run, value_name, j, k, value_func(load_pt(run, j, k)))
            save_run(run)
        end
        next!(progress; showvalues=[(:Δt, run.delta_ts[j]), (:tol, run.tols[k]), (:χ, run.bond_dims[j, k])])
    end
    finish!(progress)

    return run
end


"""
    compute_cell(s, delta_t, bcf, tol, kwargs) -> (pt, runtime, outcome)

Compute the process tensor of one grid cell with `uniTEMPO`. `outcome` is `:done`, or `:max_rank` / `:no_nc` when `uniTEMPO` stops at the bond dimension limit or finds no memory cutoff; then `pt` is `nothing` and `runtime` is `missing`. Every other error, an interrupt included, is rethrown.
"""
function compute_cell(s, delta_t::Real, bcf::Function, tol::Real, kwargs::Dict{Symbol,Any})
    t_start = time()
    try
        pt = uniTEMPO(s, delta_t, bcf, tol; kwargs..., verbose=false)
        return pt, time() - t_start, :done
    catch err
        err isa UniformTEMPO.BondDimensionLimitError && return nothing, missing, :max_rank
        err isa UniformTEMPO.MemoryCutoffError && return nothing, missing, :no_nc
        rethrow()
    end
end

"""
    check_resume(run, value_func, value_name, bcf)

Recompute the finished cell of `run` with the shortest runtime, and compare it with the record: its bond dimension, and its value of `value_name` if one is stored (`rtol = 1e-6`, far above the reproducibility of `uniTEMPO` and far below a mix-up). `bcf` and `value_func` are functions and are not stored, so this is the only check that they are the ones of the run. It costs one cell, the cheapest.
"""
function check_resume(run::ConvergenceRun, value_func::Function, value_name::String, bcf::Function)
    done = findall(==(:done), run.status)
    isempty(done) && return nothing
    j, k = Tuple(done[argmin(coalesce.(run.runtimes[done], Inf))])

    pt, _, outcome = compute_cell(run.s, run.delta_ts[j], bcf, run.tols[k], run.kwargs)
    @assert outcome == :done && bond_dim(pt) == run.bond_dims[j, k] "Resume check failed at cell ($j, $k): the bond dimension differs from the record ($(run.bond_dims[j, k])). Is bcf the one of the run?"
    has_value(run, value_name, j, k) && check_value(run, value_func, value_name, pt, j, k)
    return nothing
end

"""
    check_value(run, value_func, value_name, pt, j, k)

Check that `value_func(pt)` equals the stored value of `value_name` in cell `(j, k)` of `run`, to `rtol = 1e-6`: far above the reproducibility of `uniTEMPO`, far below a mix-up of observables.
"""
function check_value(run::ConvergenceRun, value_func::Function, value_name::String, pt::UniformPTMPO, j::Int, k::Int)
    v, v_stored = value_func(pt), run.values[value_name][j, k]
    @assert isapprox(v, v_stored; rtol=1e-6) "Resume check failed at cell ($j, $k): value_func differs from the stored \"$value_name\" (relative difference $(norm(v - v_stored) / norm(v_stored))). Is it the observable of the run?"
    return nothing
end

"""
    set_value!(run, value_name, j, k, v)

Store the value `v` of the observable `value_name` in cell `(j, k)` of `run`. The matrix of the observable is created at its first value, with the type of that value; every later value must have the same type.
"""
function set_value!(run::ConvergenceRun, value_name::String, j::Int, k::Int, v)
    if !haskey(run.values, value_name)
        run.values[value_name] = Matrix{Union{typeof(v),Missing}}(missing, size(run.status))
    end
    @assert v isa nonmissingtype(eltype(run.values[value_name])) "value_func must return the same type in every cell: got $(typeof(v)) at cell ($j, $k)."
    run.values[value_name][j, k] = v
    return nothing
end

"""
    has_value(run, value_name, j, k)

Return true if cell `(j, k)` of `run` holds a value of the observable `value_name`.
"""
has_value(run::ConvergenceRun, value_name::String, j::Int, k::Int) = haskey(run.values, value_name) && !ismissing(run.values[value_name][j, k])

"""
    provenance(record_host, folder) -> Dict{String,Any}

Return the date, the versions, the thread configuration and the machine of the current call. With `record_host = true`, also the host name, the user name, the run folder, the active project and the scheduler variables, which identify the user and are left out by default.
"""
function provenance(record_host::Bool, folder::String)
    thread_variables = ("JULIA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    call = Dict{String,Any}(
        "date" => string(now()),
        "julia_version" => string(VERSION),
        "unitempo_version" => string(pkgversion(UniformTEMPO)),
        "jld2_version" => string(pkgversion(JLD2)),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "blas_config" => string(BLAS.get_config()),
        "thread_variables" => Dict(v => ENV[v] for v in thread_variables if haskey(ENV, v)),
        "machine" => Sys.MACHINE,
        "cpu_name" => Sys.CPU_NAME,
        "cpu_threads" => Sys.CPU_THREADS,
        "total_memory_gb" => round(Sys.total_memory() / 2^30; digits=1),
    )
    if record_host
        call["hostname"] = gethostname()
        call["user"] = get(ENV, "USER", get(ENV, "USERNAME", ""))
        call["folder"] = folder
        call["project"] = something(Base.active_project(), "")
        call["scheduler_variables"] = Dict(v => ENV[v] for v in keys(ENV) if startswith(v, "SLURM_") || v in ("PBS_JOBID", "LSB_JOBID"))
    end
    return call
end

"""
    save_atomic(file; data...)

Write `data` to the JLD2 file `file` through a temporary file in the same folder, renamed over `file` at the end. A run killed at any moment leaves the old or the new file, never a half-written one.
"""
function save_atomic(file::String; data...)
    tmp = file * ".tmp"
    jldsave(tmp; data...)
    # rename replaces `file` in one step; mv(tmp, file; force=true) deletes `file` first on Julia ≤ 1.11 (CB05)
    Base.Filesystem.rename(tmp, file)
    return nothing
end

"""
    save_run(run::ConvergenceRun)

Write `run` to `<run.path>/run.jld2`. The only function that writes this file.
"""
function save_run(run::ConvergenceRun)
    save_atomic(joinpath(run.path, "run.jld2"); format=FILE_FORMAT, s=run.s, delta_ts=run.delta_ts, tols=run.tols, kwargs=run.kwargs, model=run.model,
        save_pts=run.save_pts, status=run.status, bond_dims=run.bond_dims, runtimes=run.runtimes, values=run.values, calls=run.calls)
end

"""
    pt_file(folder, j, k)

Return the file of the saved process tensor of cell `(j, k)` in the run folder `folder`.
"""
pt_file(folder::String, j::Int, k::Int) = joinpath(folder, "pts", "pt_$(j)_$(k).jld2")

"""
    load_convergence_run(path) -> ConvergenceRun

Load the convergence run saved in the folder `path` (the `<path>/<name>` of `convergence_run`).
"""
function load_convergence_run(path::AbstractString)
    folder = abspath(expanduser(path))
    file = joinpath(folder, "run.jld2")
    @assert isfile(file) "No convergence run in $folder: run.jld2 not found."
    data = load(file)
    @assert data["format"] == FILE_FORMAT "run.jld2 has format $(data["format"]); this version of UniformTEMPO reads format $FILE_FORMAT."
    return ConvergenceRun(folder, data["s"], data["delta_ts"], data["tols"], data["kwargs"], data["model"], data["save_pts"],
        data["status"], data["bond_dims"], data["runtimes"], data["values"], data["calls"])
end

"""
    load_pt(run::ConvergenceRun, j::Int, k::Int) -> UniformPTMPO

Load the saved process tensor of cell `(j, k)`, i.e. Δt = `run.delta_ts[j]` and tol = `run.tols[k]`. Needs a run with `save_pts = true`. The file also holds Δt, tol, `s`, the `uniTEMPO` keywords and `model`, e.g. `load(file, "model")` with JLD2.
"""
function load_pt(run::ConvergenceRun, j::Int, k::Int)
    file = pt_file(run.path, j, k)
    @assert isfile(file) "No saved process tensor for cell ($j, $k): status $(run.status[j, k]), save_pts = $(run.save_pts)."
    return load(file, "pt")
end

end
