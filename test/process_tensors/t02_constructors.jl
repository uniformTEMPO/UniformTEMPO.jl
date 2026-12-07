# T02 (test_plan.md): UniformPTMPO_from_hamiltonian and UniformPTMPO_from_GKSL (and through them UniformPTMPO_from_channel)
# against exact joint system-bath evolution.
# Runs on its own with `julia --project=. test/process_tensors/t02_constructors.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T02: UniformPTMPO_from_hamiltonian and _from_GKSL against exact joint evolution" begin
    Random.seed!(2)
    Δt, n = 0.1, 50

    # (a) Unitary system + bath: qutrit system, qubit bath, random Hamiltonian ordered as kron(system, bath).
    # Unequal dimensions, so that swapping system and bath indices cannot go unnoticed.
    d_s, d_b = 3, 2
    H = random_hermitian(d_s * d_b)
    ρ_s = random_density_matrix(d_s)
    ρ_b = random_density_matrix(d_b)
    pt = UniformTEMPO.UniformPTMPO_from_hamiltonian(Δt, H, ρ_b)
    @test pt.s_dim == d_s
    @test pt.delta_t == Δt
    @test bond_dim(pt) == d_b^2
    # reference: Tr_B[U(t) (ρ_s ⊗ ρ_b) U(t)†] with U(t) = exp(-iHt)
    U(t) = exp(-im * H * t)
    ρ_exact = [ptrace_bath(U(k * Δt) * kron(ρ_s, ρ_b) * U(k * Δt)', d_s, d_b) for k in 0:n]
    ρ_t = evolve(pt, ρ_s, n)
    @test length(ρ_t) == n + 1
    # atol 1e-10: identity computed by two routes in floating point (observed ~1e-14)
    @test maximum(norm(ρ_t[k] - ρ_exact[k]) for k in 1:n+1) <= 1e-10
    # return_full: the joint state, with rows the bath Liouville index of vec(ρ_b) and columns the system index of vec(ρ_s)
    ρ_joint = U(n * Δt) * kron(ρ_s, ρ_b) * U(n * Δt)'
    ρ_joint_pt = reshape(permutedims(reshape(ρ_joint, d_b, d_s, d_b, d_s), (1, 3, 2, 4)), d_b^2, d_s^2)
    @test norm(evolve(pt, ρ_s, n; return_full=true) - ρ_joint_pt) <= 1e-10 # atol: as above

    # (b) Qubit + damped pseudomode (the T16 spin-boson model, with h_s inside the system-bath Hamiltonian):
    # H = h_s ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    # The Fock cutoff need not be converged: package and reference use the same truncated model.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    h_s = 0.2σz + 0.4σy
    a = annihilation(N_b)
    H_sb = kron(h_s, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    ρ_s = random_density_matrix(2)
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)
    @test pt.s_dim == 2
    @test bond_dim(pt) == N_b^2
    # reference: Tr_B[exp(𝓛t) (ρ_s ⊗ |0⟩⟨0|)], with 𝓛 built from the master equation in exact_references.jl
    𝓛 = lindbladian(H_sb, [L])
    ρ_exact = [ptrace_bath(reshape(exp(𝓛 * k * Δt) * vec(kron(ρ_s, ρ_vac)), 2N_b, 2N_b), 2, N_b) for k in 0:n]
    ρ_t = evolve(pt, ρ_s, n)
    @test maximum(norm(ρ_t[k] - ρ_exact[k]) for k in 1:n+1) <= 1e-10 # atol: as in (a)

    # (c) Inputs that are rejected: a bath state that does not fit the Hamiltonian, and a non-positive time step (B06).
    H = random_hermitian(6)
    @test_throws AssertionError UniformTEMPO.UniformPTMPO_from_hamiltonian(Δt, H, random_density_matrix(4))
    @test_throws AssertionError UniformTEMPO.UniformPTMPO_from_hamiltonian(-Δt, H, random_density_matrix(2))
    @test_throws AssertionError UniformTEMPO.UniformPTMPO_from_GKSL(0.0, H_sb, [L], ρ_vac)
    @test_throws AssertionError UniformTEMPO.UniformPTMPO_from_channel(-Δt, Matrix{ComplexF64}(I, 36, 36), random_density_matrix(2))
end
