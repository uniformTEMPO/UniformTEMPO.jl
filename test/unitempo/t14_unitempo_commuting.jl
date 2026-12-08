# T14 (test_plan.md): `uniTEMPO` with a list of commuting coupling operators, against exact identities of the
# Gaussian influence functional, and its check of the input sizes.
# Runs on its own with `julia --project=. test/unitempo/t14_unitempo_commuting.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random

@testset "T14: uniTEMPO with commuting coupling operators" begin
    Random.seed!(14) # random paths
    # two exponential bath correlation functions α(τ) = g² exp(-κ|τ| - iΩτ): α₁ of T01 (g = 0.5, κ = Ω = 1),
    # and α₂ with g = 0.3, κ = 2, Ω = -0.5
    α₁(t) = 0.25 * exp(-abs(t) - im * t)
    α₂(t) = 0.09 * exp(-2 * abs(t) + 0.5im * t)
    Δt = 0.1
    σz = [1 0; 0 -1]
    Z1, Z2 = kron(σz, I(2)), kron(I(2), σz) # σz on the first and on the second of two qubits
    c = 0.6 # correlation of the two baths in (d)
    # exact influence functional of a single coupling operator s with bath correlation function bcf (T01)
    influence(s, bcf, μ_path) = UniformTEMPO.exact_gaussian_influence(s, Δt, bcf, μ_path)

    # The influence functional of commuting operators s_i is the exponential of a sum over pairs (i, j), weighted by
    # the bath correlation matrix α_ij. Each case below is an exact identity between the list form and one or two
    # single-operator influence functionals (exact_gaussian_influence, validated in T01), which keep the whole memory
    # and are not compressed. Entries: coupling operators, bath correlation matrix, reference, SVD cutoffs tol.
    cases = (
        # (a) two independent baths on the same σz act as one bath α₁ + α₂
        ([σz, σz], t -> [α₁(t) 0; 0 α₂(t)], μ_path -> influence(σz, t -> α₁(t) + α₂(t), μ_path), (1e-7, 1e-9, 1e-11)),
        # (b) one bath coupled twice to σz: the operator 2σz, that is σz with 4α₁ (path values 0.004 to 0.05)
        ([σz, σz], t -> α₁(t) * ones(2, 2), μ_path -> influence(σz, t -> 4 * α₁(t), μ_path), (1e-7, 1e-9, 1e-11)),
        # (c) two qubits with independent baths: the product of the two influence functionals
        ([Z1, Z2], t -> [α₁(t) 0; 0 α₂(t)], μ_path -> influence(Z1, α₁, μ_path) * influence(Z2, α₂, μ_path), (1e-7, 1e-9, 1e-11)),
        # (d) two qubits with correlated baths: α₁ [1 c; c 1] = α₁ (v vᵀ + w wᵀ) with v = (1, c), w = (0, √(1 - c²)),
        # so two independent baths α₁ couple to Z1 + c Z2 and to √(1 - c²) Z2. Without tol = 1e-11, where the bond
        # dimension reaches 267 and the build takes about 25 s.
        ([Z1, Z2], t -> α₁(t) * [1 c; c 1], μ_path -> influence(Z1 + c * Z2, α₁, μ_path) * influence(sqrt(1 - c^2) * Z2, α₁, μ_path), (1e-7, 1e-9)),
    )
    for (s_ops, bcf, reference, tols) in cases
        d = size(s_ops[1], 1)
        # 20 random Liouville paths, μ = i + (j - 1)d for ρ[i, j], of 400 steps: longer than the memory cutoff n_c
        paths = [rand(1:d^2, 400) for _ in 1:20]
        exact = [reference(μ_path) for μ_path in paths]
        errors = Float64[]
        for tol in tols
            pt = uniTEMPO(s_ops, Δt, bcf, tol)
            @test (pt.s_dim, pt.delta_t) == (d, Δt)
            # atol 1000·tol, as in T12: the path error follows the SVD cutoff tol, with a prefactor that tol does
            # not fix (observed at most 35·tol over seeds 1–20). Before the fix of B03 (issue #3), (a) and (b)
            # stopped at 1.7e-5 and 5e-6 for every tol.
            push!(errors, maximum(abs(pt(μ_path) - value) for (μ_path, value) in zip(paths, exact)))
            @test errors[end] <= 1000 * tol
        end
        @test all(diff(errors) .< 0) # the error falls as tol falls
    end

    # (e) Input sizes. The bath correlation matrix must be m × m for m coupling operators, as a function and as
    # precomputed η; the size is checked before the memory cutoff is searched (B23).
    message = "Number of coupling operators and size of bath correlation functions must match."
    for bcf in (t -> α₁(t) * ones(1, 1), t -> α₁(t) * ones(3, 3)), auto_nc in (true, false)
        @test_throws message uniTEMPO([σz, σz], Δt, bcf, 1e-9; auto_nc=auto_nc, n_c=64)
    end
    η = UniformTEMPO.compute_η(α₁, Δt, 64)
    @test_throws message uniTEMPO([σz, σz], Δt, reshape(η, :, 1, 1), 1e-9)
    @test_throws "All coupling operators must have the same dimension" uniTEMPO([σz, Z1], Δt, t -> α₁(t) * ones(2, 2), 1e-9)
end
