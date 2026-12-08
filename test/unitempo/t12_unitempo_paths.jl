# T12 (test_plan.md): `uniTEMPO` with a single coupling operator, its path values `pt(μ_path)` and the handling of the
# eigenbasis of the coupling operator (degeneracy filter, rotated operators).
# Runs on its own with `julia --project=. test/unitempo/t12_unitempo_paths.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T12: uniTEMPO path values and basis handling" begin
    Random.seed!(12) # random paths, rotations, h_s and ρ_0
    # exponential bath correlation function of T01, α(τ) = g² exp(-κ|τ| - iΩτ)
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    Δt = 0.1
    σz = [1 0; 0 -1]
    s_3 = diagm([1.0, 1.0, -1.0]) # degenerate: levels 1 and 2 share the eigenvalue 1
    # Random Liouville paths, μ = i + (j - 1)d for ρ[i, j], of 400 steps: longer than the memory cutoff n_c
    # (128 to 256 steps for the tolerances below), so that the cutoff enters the comparison
    L = 400

    # (a) σz and (b) the degenerate s_3: path values against the exact influence functional (validated in T01),
    # which keeps the whole memory and is not compressed. The path error follows the SVD cutoff tol, with a
    # prefactor that is not fixed by tol: atol 1000·tol at each tol (observed at most 134·tol over seeds 1–20).
    for s in (σz, s_3)
        d = size(s, 1)
        paths = [rand(1:d^2, L) for _ in 1:20]
        exact = [UniformTEMPO.exact_gaussian_influence(s, Δt, α, μ_path) for μ_path in paths]
        errors = Float64[]
        for tol in (1e-7, 1e-9, 1e-11)
            pt = uniTEMPO(s, Δt, α, tol)
            push!(errors, maximum(abs(pt(μ_path) - value) for (μ_path, value) in zip(paths, exact)))
            @test errors[end] <= 1000 * tol
        end
        @test errors[1] > errors[2] > errors[3] # the error falls as tol falls
    end

    # (b) The degeneracy filter: the influence functional depends only on the eigenvalues of s along the path, so for
    # s_3 it equals that of σz on the path with level 2 replaced by level 1, which has the same eigenvalue.
    pt_2 = uniTEMPO(σz, Δt, α, 1e-9)
    pt_3 = uniTEMPO(s_3, Δt, α, 1e-9)
    @test bond_dim(pt_3) == bond_dim(pt_2)
    level = [1, 1, 2] # level of σz with the same eigenvalue as level i of s_3
    to_σz(μ) = level[(μ-1)%3+1] + (level[(μ-1)÷3+1] - 1) * 2 # ρ[i, j] of s_3 → ρ[level[i], level[j]] of σz
    paths = [rand(1:9, L) for _ in 1:20]
    # atol 1e-12: both process tensors are built from the same influence network, so they differ by rounding only
    @test maximum(abs(pt_3(μ_path) - pt_2(to_σz.(μ_path))) for μ_path in paths) <= 1e-12

    # (c) A rotated coupling operator s′ = V s V⁻¹ with V = exp(iH): with h′ = V h V⁻¹ and ρ_0′ = V ρ_0 V⁻¹, the
    # dynamics is ρ′(t) = V ρ(t) V⁻¹. For s_3 the eigenvectors of s′ in the degenerate pair are an arbitrary basis.
    # s′ is hermitian only up to rounding, so it is passed as Hermitian(s′) (B18), in the single and the list form.
    n = 100
    for s in (σz, s_3)
        d = size(s, 1)
        H = random_hermitian(d)
        V, V⁻¹ = exp(im * H), exp(-im * H)
        s′ = V * s * V⁻¹
        h = random_hermitian(d)
        ρ_0 = random_density_matrix(d)
        ρ_t = evolve(uniTEMPO(s, Δt, α, 1e-9), ρ_0, n; h_s=h)
        for pt′ in (uniTEMPO(Hermitian(s′), Δt, α, 1e-9), uniTEMPO([Hermitian(s′)], Δt, t -> α(t) * ones(1, 1), 1e-9))
            ρ′_t = evolve(pt′, V * ρ_0 * V⁻¹, n; h_s=V * h * V⁻¹)
            # atol 1e-10: the influence network depends only on the eigenvalues of s, which agree to about 1e-15, so
            # the two process tensors differ by the change of basis
            @test maximum(norm(ρ′_t[k] - V * ρ_t[k] * V⁻¹) for k in 1:n+1) <= 1e-10
        end
    end

    # The hermiticity check is exact (B18): an operator that is hermitian up to 1e-16 is rejected as it is, in both
    # forms, and accepted as Hermitian(s), which takes its upper triangle.
    s_rounded = σz + [0 1e-16; 0 0]
    @test_throws "must be hermitian" uniTEMPO(s_rounded, Δt, α, 1e-9)
    @test_throws "must be hermitian" uniTEMPO([s_rounded], Δt, t -> α(t) * ones(1, 1), 1e-9)
    @test bond_dim(uniTEMPO(Hermitian(s_rounded), Δt, α, 1e-9)) == bond_dim(pt_2)
end
