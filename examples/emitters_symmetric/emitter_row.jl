# m two-level emitters on neighbouring sites of a row in a d-dimensional cubic bosonic lattice (hopping J = 1), coupled
# in the rotating-wave approximation, g² = α J², zero temperature, emitter frequency ω_e at the lower band edge (−4J in
# 2D), all emitters initially excited, no drive. Computes the occupations n_l(t) with the causal TEMPO contraction of
# the reduced single-layer network (rwa_network.jl), using the U(1) symmetry (conserved excitation number) and the
# reflection symmetry of the row (rwa_blocks.jl). Data of the emitter figure of the paper:
#   m = 2, 3: dt 0.2, tol 4e-9;  m = 4: dt 0.2, tol 1.2e-7;  t_max = 100.
# m = 4 at tol 1.2e-7 takes about three days on 16 cores and ~40 GB (bond dimension up to ~1100); m = 2 takes minutes.
# The run is resumable: the contraction state is saved every CKPT_INTERVAL seconds (default 3600) and after the last
# step to <out_dir>/<tag>.ckpt, and a rerun with the same arguments continues from there.
#
# usage: julia --project=examples/emitters_symmetric examples/emitters_symmetric/emitter_row.jl <m> <dt> <tol> <t_max> [out_dir]
# Output: <out_dir>/<tag>.csv with t, n_1..n_m, trace, chi (largest bond), wall_s (cumulative contraction time).
# BLAS threads: set with OPENBLAS_NUM_THREADS (Julia itself runs on one thread).
using LinearAlgebra, Printf, SpecialFunctions
include(joinpath(@__DIR__, "rwa_network.jl"))
include(joinpath(@__DIR__, "rwa_blocks.jl"))
using .RWANetwork, .RWABlocks

m, dt, tol, tmax = parse(Int, ARGS[1]), parse(Float64, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4])
out = length(ARGS) >= 5 ? ARGS[5] : "emitter_row_results"

# model
const α = 0.1          # g² / J²
const dim = 2          # lattice dimension
const ω_e = -4.0       # emitter frequency relative to the band centre (lower band edge of the 2D lattice)
# bath correlation between emitters i and j (sites (i, 0, ...) and (j, 0, ...)) in the frame rotating with ω_e
kernel(t, i, j) = α * exp(im * ω_e * t) * besselj0(2t)^(dim - 1) * besselj(j - i, 2t) * (im * 1.0)^(j - i)
excited = ComplexF64[1, 0]                                     # |1⟩ = excited = first basis state
ψ0 = reduce(kron, fill(excited, m))
ρ0 = ψ0 * ψ0'
n_ops = [reduce(kron, [j == i ? ComplexF64[1 0; 0 0] : Matrix{ComplexF64}(I, 2, 2) for j in 1:m]) for i in 1:m]

# network (memory over the full simulation time)
mkpath(out)
n = round(Int, tmax / dt)
tag = @sprintf("emitter_row_m%d_d%d_dt%g_tol%.1e_t%g", m, dim, dt, tol, tmax)
file, ckpt = joinpath(out, tag * ".csv"), joinpath(out, tag * ".ckpt")
ckpt_interval = parse(Float64, get(ENV, "CKPT_INTERVAL", "3600"))
t0 = time()
p = rwa_parts(m)
κ = memory_coefficients(kernel, m, dt, n)
inf = block_influence(p, κ, dt)
@printf("m %d, dt %g, tol %g, %d steps; legs: path %d, line %d; setup %.1f s\n", m, dt, tol, n, p.nZ, p.nW, time() - t0)
row(io, t, ρ, χ, wall) = (@printf(io, "%.4f,%s,%.10f,%d,%.2f\n", t, join([@sprintf("%.10f", real(tr(o * ρ))) for o in n_ops], ","), real(tr(ρ)), χ, wall); flush(io))

if isfile(ckpt)
    mps, meta = load_state(ckpt, inf)
    @assert meta.n == n && meta.dt == dt && meta.tol == tol && meta.m == m "checkpoint belongs to another run"
    i0, log_norm, remaining, wall0 = meta.i, meta.log_norm, meta.remaining, meta.wall
    i0 == n && (println("already complete: ", file); exit())
    # drop rows written after the checkpoint (they are recomputed)
    kept = filter(l -> startswith(l, "#") || startswith(l, "t,") || parse(Float64, split(l, ",")[1]) <= i0 * dt + dt / 2, readlines(file))
    write(file, join(kept, "\n") * "\n")
    io = open(file, "a")
    println(io, "# resumed at step $i0")
    println("resuming at step $i0 of $n")
else
    mps = initial_mps(inf, ρ0, min(inf.n_c, n))
    i0, log_norm, remaining, wall0 = 0, 0.0, n, 0.0
    io = open(file, "w")
    println(io, "# emitter row, U(1) x Z2 causal TEMPO: m=$m, dim $dim, ω_e=$ω_e, α=$α, dt=$dt tol=$tol n=$n")
    println(io, "t," * join(["n_$i" for i in 1:m], ",") * ",trace,chi,wall_s")
    row(io, 0.0, ρ0, 1, 0.0)
end
t_start, t_ckpt = time(), time()
for i in i0+1:n
    global mps, log_norm, remaining, t_ckpt
    remaining -= 1
    log_norm += RWABlocks.block_layer!(mps, inf, min(inf.n_c, remaining), tol)
    ρ_r, log_scale = RWABlocks.block_readout(mps, inf)
    wall = wall0 + time() - t_start
    row(io, i * dt, exp(log_norm + log_scale) * ρ_r, bond_stats(mps).χ, wall)
    if time() - t_ckpt > ckpt_interval || i == n
        save_state(ckpt, mps, inf, (; i, n, dt, tol, m, log_norm, remaining, wall))
        t_ckpt = time()
    end
end
close(io)
println("wrote ", file, ", contraction ", round(wall0 + time() - t_start; digits=1), " s")
