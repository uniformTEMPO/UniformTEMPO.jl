# T13 (test_plan.md): the input forms, keyword options, input checks and warnings of `uniTEMPO`.
# Runs on its own with `julia --project=. test/unitempo/t13_unitempo_options.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random

@testset "T13: uniTEMPO input forms and options" begin
    Random.seed!(13) # random paths
    # the T12(a) model: σz coupled to the exponential bath correlation function of T01, α(τ) = g² exp(-κ|τ| - iΩτ)
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    Δt, tol = 0.1, 1e-9
    σz = [1 0; 0 -1]
    # 20 random Liouville paths of 400 steps, longer than the automatic memory cutoff (n_c = 256 here)
    paths = [rand(1:4, 400) for _ in 1:20]
    exact = [UniformTEMPO.exact_gaussian_influence(σz, Δt, α, μ_path) for μ_path in paths]
    pt = uniTEMPO(σz, Δt, α, tol) # default options

    # (a) Inputs that describe the same computation give the same process tensor.
    # atol 1e-12: the same operations, so they differ by rounding at most (observed exactly 0)
    for pt_same in (
        uniTEMPO(σz, Δt, UniformTEMPO.compute_η(α, Δt, 1000), tol), # bcf as precomputed η, longer than n_c
        uniTEMPO([σz], Δt, t -> α(t) * ones(1, 1), tol),            # list form, with a 1 × 1 bcf matrix
        uniTEMPO(σz, Δt, α, tol; auto_nc=false, n_c=512),          # fixed memory cutoff, twice the automatic one
        uniTEMPO(σz, Δt, α, tol; ftype=Float64),                   # the only ftype that works for now (B19, issue #8)
    )
        @test maximum(abs(pt_same(μ_path) - pt(μ_path)) for μ_path in paths) <= 1e-12
    end

    # (b) Options that change the compression, against the exact influence functional (validated in T01), with the
    # bound of T12: atol 1000·tol, as the path error follows the SVD cutoff with a prefactor that tol does not fix.
    # Low-rank SVD with the :abs criterion s_i / s_1 > tol, as the docstring recommends; the error falls as tol falls.
    errors = Float64[]
    for tol_abs in (1e-7, 1e-9, 1e-11)
        pt_abs = uniTEMPO(σz, Δt, α, tol_abs; low_rank_svd=true, truncation=:abs)
        push!(errors, maximum(abs(pt_abs(μ_path) - value) for (μ_path, value) in zip(paths, exact)))
        @test errors[end] <= 1000 * tol_abs
    end
    @test errors[1] > errors[2] > errors[3]
    # SVD filtering on the physical indices, with filtering tolerances below tol (B22): the result approaches the
    # default process tensor as the filtering tolerance falls
    distances = Float64[]
    for tol_filter in (1e-10, 1e-12)
        pt_filter = uniTEMPO(σz, Δt, α, tol; svd_filtering_tol=tol_filter)
        @test maximum(abs(pt_filter(μ_path) - value) for (μ_path, value) in zip(paths, exact)) <= 1000 * tol
        push!(distances, maximum(abs(pt_filter(μ_path) - pt(μ_path)) for μ_path in paths))
    end
    @test distances[1] > distances[2]

    # (c) cap_rank caps the bond dimension without an error, at the cost of accuracy; max_rank throws (C5, B22)
    pt_cap = uniTEMPO(σz, Δt, α, tol; cap_rank=10)
    @test bond_dim(pt_cap) <= 10 < bond_dim(pt)
    error_cap = maximum(abs(pt_cap(μ_path) - value) for (μ_path, value) in zip(paths, exact))
    error_default = maximum(abs(pt(μ_path) - value) for (μ_path, value) in zip(paths, exact))
    @test error_cap > error_default
    @test_throws ErrorException("Algorithm reached bond dimension limit 5.") uniTEMPO(σz, Δt, α, tol; max_rank=5)
    @test_throws ErrorException("Algorithm reached bond dimension limit 5.") uniTEMPO([σz], Δt, t -> α(t) * ones(1, 1), tol; max_rank=5)

    # (d) Input checks and warnings
    @test_throws "must be hermitian" uniTEMPO([0 1; 0 0], Δt, α, tol)
    @test_throws ArgumentError uniTEMPO(σz, Δt, α, tol; truncation=:foo) # B21
    # the automatic search for the memory cutoff stops at n_c
    @test_throws "Could not find a memory cutoff" uniTEMPO(σz, Δt, α, tol; n_c=8)
    # a fixed memory cutoff that is too short for tol
    @test_logs (:warn, r"memory cutoff n_c may be too small") match_mode = :any uniTEMPO(σz, Δt, α, tol; auto_nc=false, n_c=8)
    # a coupling operator proportional to the identity, or zero, has no influence: the trivial process tensor (B20)
    for s in (zeros(2, 2), Matrix(1.0I, 2, 2), 2 * Matrix(1.0I, 2, 2))
        pt_trivial = uniTEMPO(s, Δt, α, tol)
        @test bond_dim(pt_trivial) == 1
        @test all(pt_trivial(μ_path) == 1 for μ_path in paths)
    end
end
