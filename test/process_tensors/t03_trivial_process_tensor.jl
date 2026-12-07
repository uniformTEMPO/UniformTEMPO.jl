# T03 (test_plan.md): the trivial process tensor UniformPTMPO(s_dim, Δt) with a constant system Hamiltonian.
# Runs on its own with `julia --project=. test/process_tensors/t03_trivial_process_tensor.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T03: Trivial process tensor and constant system Hamiltonian" begin
    Random.seed!(3)
    Δt, n = 0.1, 50
    for d in (2, 3)
        h_s = random_hermitian(d)
        ρ_0 = random_density_matrix(d)
        pt = UniformPTMPO(d, Δt)
        @test pt.s_dim == d
        @test pt.delta_t == Δt
        @test bond_dim(pt) == 1
        @test pt(rand(1:d^2, 30)) == 1 # the trivial process tensor is the identity on every path
        @test include_system_hamiltonian(pt, nothing) === pt

        # reference: e^{-i h_s t} ρ_0 e^{i h_s t}; the symmetric splitting is exact for the trivial process tensor
        U(t) = exp(-im * h_s * t)
        ρ_exact = [U(k * Δt) * ρ_0 * U(k * Δt)' for k in 0:n]
        ρ_t = evolve(pt, ρ_0, n; h_s=h_s)
        @test length(ρ_t) == n + 1
        # atol 1e-10: identity computed by two routes in floating point (observed ~1e-14)
        @test maximum(norm(ρ_t[k] - ρ_exact[k]) for k in 1:n+1) <= 1e-10
        # the Hamiltonian included in the process tensor directly, then evolved without h_s
        pt_h = include_system_hamiltonian(pt, h_s)
        @test bond_dim(pt_h) == 1
        ρ_t = evolve(pt_h, ρ_0, n)
        @test maximum(norm(ρ_t[k] - ρ_exact[k]) for k in 1:n+1) <= 1e-10 # atol: as above
        # return_full: with a bond-1 bath, the full state is the row vector vec(ρ(t))
        ρ_full = evolve(pt, ρ_0, n; h_s=h_s, return_full=true)
        @test size(ρ_full) == (1, d^2)
        @test norm(ρ_full - transpose(vec(ρ_exact[end]))) <= 1e-10 # atol: as above

        # rejected inputs: non-positive time step, Hamiltonian of the wrong size
        @test_throws AssertionError UniformPTMPO(d, 0.0)
        @test_throws AssertionError UniformPTMPO(d, -Δt)
        @test_throws AssertionError include_system_hamiltonian(pt, random_hermitian(d + 1))
        @test_throws AssertionError evolve(pt, ρ_0, n; h_s=random_hermitian(d + 1))
    end
end
