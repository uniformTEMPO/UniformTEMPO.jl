# T29 (test_plan.md): the uniform-MPS helpers `left_orthogonalize`, `right_orthogonalize` and `fixed_points`, used by
# `truncate` (T07). The assertions are those of the pre-existing test/test_uniform_MPS.jl (as of b76a018), moved here
# unchanged.
# Runs on its own with `julia --project=. test/process_tensors/t29_uniform_mps_helpers.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using Random

@testset "T29: left_orthogonalize, right_orthogonalize and fixed_points" begin
    Random.seed!(29)

    # A random uniform MPS tensor of bond dimension 3 and physical dimension 2. The gauge relations hold to the
    # convergence tolerance of the iterative QR (tol = 1e-14 by default), for entries of order one: atol 1e-12
    # (observed at most 1.3e-14, seeds 1–200).
    tol = 1e-12
    d = 2
    bd = 3
    x = randn(ComplexF64, bd, d, bd)

    L, xl = UniformTEMPO.left_orthogonalize(x)
    @test isapprox((L*reshape(x, bd, d * bd))[:], (reshape(xl, bd * d, bd)*L)[:], atol=tol)

    R, xr = UniformTEMPO.right_orthogonalize(x)
    @test isapprox((reshape(x, bd * d, bd)*R)[:], (R*reshape(xr, bd, bd * d))[:], atol=tol)

    # the left fixed point is normalised against the right one by construction (default isapprox tolerance)
    v1, v2 = UniformTEMPO.fixed_points(x[:, 1, :])
    @test transpose(v1) * v2 ≈ 1.0
end
