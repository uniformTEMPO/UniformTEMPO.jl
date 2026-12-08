# T09 (test_plan.md): `steadystate`, with the default Krylov solver and with `ED = true`, plus `return_full`.
# Runs on its own with `julia --project=. test/process_tensors/t09_steadystate.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T09: steadystate" begin
    Random.seed!(9) # the Krylov solver starts from a random vector
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    d, Δt = 2, 0.1
    # Qubit + damped pseudomode (the T02(b) model, with h = 0.2σz + 0.4σy inside the system-bath Hamiltonian):
    # H = h ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a. The process tensor is exact, and its bath index is
    # the physical bath Liouville index (v_r = vec(ρ_vac), v_l = vec(1)).
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    h = 0.2σz + 0.4σy
    a = annihilation(N_b)
    H_sb = kron(h, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)

    # reference: the joint steady state, the null vector of 𝓛, with trace 1; its system state; and the joint state
    # in the process-tensor layout (rows: bath Liouville index, columns: system Liouville index), as in T02
    v = nullspace(lindbladian(H_sb, [L]))
    @test size(v, 2) == 1 # unique steady state
    ρ_SB = reshape(v, d * N_b, d * N_b)
    ρ_SB = ρ_SB / tr(ρ_SB)
    ρ_exact = ptrace_bath(ρ_SB, d, N_b)
    x_exact = reshape(permutedims(reshape(ρ_SB, N_b, d, N_b, d), (1, 3, 2, 4)), N_b^2, d^2)

    # (a) The system steady state from both solvers: equal to the reference and to each other, and a density matrix.
    # atol 1e-10: Krylov residual tolerance 1e-12 divided by the gap |1 − λ₂| ≈ 0.04 of q gives about 3e-11; ED is
    # limited by the eigenvector conditioning (observed at most 2.3e-13)
    ρ_krylov = steadystate(pt)
    ρ_ED = steadystate(pt; ED=true)
    @test norm(ρ_krylov - ρ_ED) <= 1e-10
    for ρ in (ρ_krylov, ρ_ED)
        @test norm(ρ - ρ_exact) <= 1e-10
        @test norm(ρ - ρ') <= 1e-10
        @test abs(tr(ρ) - 1) <= 1e-12 # normalised by its own trace
        @test minimum(eigvals(Hermitian(ρ))) >= -1e-10
    end

    # (b) return_full: the joint steady state, a fixed point of one step of q, from which evolve stays at ρ_ss
    q = reshape(pt.q, size(pt.q, 1) * size(pt.q, 2), :)
    for use_ED in (false, true)
        x = steadystate(pt; return_full=true, ED=use_ED)
        @test size(x) == (bond_dim(pt), d^2)
        @test norm(x - x_exact) <= 1e-10 # atol: as in (a)
        @test norm(reshape(q * x[:], size(x)) - x) <= 1e-10
        ρ_t = evolve(pt, x, 20)
        @test maximum(norm(ρ - ρ_exact) for ρ in ρ_t) <= 1e-10
    end

    # (c) The keyword h_s: the same steady state as with h_s included in the process tensor beforehand.
    # The process tensor now holds the bath part only.
    H_b = g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    pt_b = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_b, [L], ρ_vac)
    pt_h = include_system_hamiltonian(pt_b, h)
    # atol 1e-12: the same transfer matrix, diagonalized twice
    @test norm(steadystate(pt_b; h_s=h, ED=true) - steadystate(pt_h; ED=true)) <= 1e-12
    @test norm(steadystate(pt_b; h_s=h) - steadystate(pt_h)) <= 1e-10 # atol: two random Krylov starts, as in (a)
end
