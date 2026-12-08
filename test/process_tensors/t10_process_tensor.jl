# T10 (test_plan.md): `process_tensor`, with and without ρ₀, and `pt_to_choi`.
# Runs on its own with `julia --project=. test/process_tensors/t10_process_tensor.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T10: process_tensor and pt_to_choi" begin
    Random.seed!(10)
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    d, Δt = 2, 0.1
    # Qubit + damped pseudomode (the T02(b) model, with 0.2σz + 0.4σy inside the system-bath Hamiltonian):
    # H = h ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum. A further h_s is passed as keyword.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    a = annihilation(N_b)
    H_sb = kron(0.2σz + 0.4σy, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)
    h_s = 0.5σz
    ρ_0 = random_density_matrix(d)

    # Interventions are superoperators on vec(ρ): unitary kicks ρ ↦ UρU†. A process tensor T[μ_I, μ_O, ...] is
    # contracted with an intervention A as A[μ_O, μ_I]; A_2 is not symmetric, so swapping μ_I and μ_O would show.
    U_1 = exp(-0.3im * σx)
    U_2 = exp(-0.5im * σy)
    A_1 = superoperator(ρ -> U_1 * ρ * U_1', d)
    A_2 = superoperator(ρ -> U_2 * ρ * U_2', d)
    @test norm(A_2 - transpose(A_2)) > 0.1

    # (a) Two interventions, n = [10, 20]: T[μ¹_I, μ¹_O, μ²_I]. The identity intervention reproduces evolve.
    T = process_tensor(pt, ρ_0, [10, 20]; h_s=h_s)
    @test size(T) == (d^2, d^2, d^2)
    ρ_T = zeros(ComplexF64, d^2)
    for μ in 1:d^2
        ρ_T .+= T[μ, μ, :]
    end
    # atol 1e-10: the same exact propagators along both routes, floating-point rounding only (observed at most 1.3e-14
    # in this test over seeds 1–20, apart from (d))
    @test norm(ρ_T - vec(evolve(pt, ρ_0, 20; h_s=h_s)[end])) <= 1e-10

    # (b) A kick A_2 at step 10. Reference: evolve to step 10, apply A_2 to the system index of the full state,
    # evolve on to step 20.
    ρ_T = zeros(ComplexF64, d^2)
    for μ_I in 1:d^2, μ_O in 1:d^2
        ρ_T .+= T[μ_I, μ_O, :] * A_2[μ_O, μ_I]
    end
    x = evolve(pt, ρ_0, 10; h_s=h_s, return_full=true)
    ρ_ref = evolve(pt, x * transpose(A_2), 10; h_s=h_s)[end]
    @test norm(ρ_T - vec(ρ_ref)) <= 1e-10 # atol: as in (a)

    # Three interventions, n = [5, 12, 20], with A_1 at step 5 and A_2 at step 12
    T_3 = process_tensor(pt, ρ_0, [5, 12, 20]; h_s=h_s)
    @test size(T_3) == (d^2, d^2, d^2, d^2, d^2)
    ρ_T = zeros(ComplexF64, d^2)
    for μ1_I in 1:d^2, μ1_O in 1:d^2, μ2_I in 1:d^2, μ2_O in 1:d^2
        ρ_T .+= T_3[μ1_I, μ1_O, μ2_I, μ2_O, :] * A_1[μ1_O, μ1_I] * A_2[μ2_O, μ2_I]
    end
    x = evolve(pt, ρ_0, 5; h_s=h_s, return_full=true)
    x = evolve(pt, x * transpose(A_1), 7; h_s=h_s, return_full=true)
    ρ_ref = evolve(pt, x * transpose(A_2), 8; h_s=h_s)[end]
    @test norm(ρ_T - vec(ρ_ref)) <= 1e-10 # atol: as in (a)

    # (c) Without ρ₀ an index μ⁰ for the initial state comes first; contracted with vec(ρ₀) it gives T
    T_0 = process_tensor(pt, [10, 20]; h_s=h_s)
    @test size(T_0) == (d^2, d^2, d^2, d^2)
    T_ρ = zeros(ComplexF64, d^2, d^2, d^2)
    for μ_0 in 1:d^2
        T_ρ .+= T_0[μ_0, :, :, :] * ρ_0[μ_0]
    end
    @test norm(T_ρ - T) <= 1e-10 # atol: as in (a)

    # (d) The stationary process tensor, from the full steady state (T09) with a first intervention at step 0:
    # with the identity intervention the state stays at ρ_ss
    x_ss = steadystate(pt; h_s=h_s, return_full=true)
    T_ss = process_tensor(pt, x_ss, [0, 10]; h_s=h_s)
    ρ_T = zeros(ComplexF64, d^2)
    for μ in 1:d^2
        ρ_T .+= T_ss[μ, μ, :]
    end
    # atol 1e-10: Krylov steady state accurate to about 3e-11 (T09); the two calls start from different random vectors
    # (observed at most 1.9e-12 over seeds 1–20)
    @test norm(ρ_T - vec(steadystate(pt; h_s=h_s))) <= 1e-10

    # (e) pt_to_choi, for an odd (with ρ₀) and an even (without ρ₀) number of indices: a Hermitian, positive
    # semidefinite matrix of unit trace. atol 1e-10: the process is exactly CP, so only rounding enters.
    for T_any in (T, T_0)
        χ = pt_to_choi(T_any)
        D_χ = isqrt(length(χ))
        χ = reshape(χ, D_χ, D_χ)
        @test norm(χ - χ') <= 1e-10
        @test minimum(eigvals(Hermitian(χ))) >= -1e-10
        @test abs(tr(χ) - 1) <= 1e-10
    end
    # One step without ρ₀: T[μ⁰, μ¹] = Φ[μ¹, μ⁰], the dynamical map. Its Choi tensor, reshaped into a matrix, has the
    # input as the fast index; choi_channel (T05) has it in the first kron factor. They agree once the factors are
    # swapped (C16).
    χ_1 = reshape(pt_to_choi(process_tensor(pt, [10]; h_s=h_s)), d^2, d^2)
    χ_swapped = reshape(permutedims(reshape(χ_1, d, d, d, d), (2, 1, 4, 3)), d^2, d^2)
    @test norm(χ_swapped - choi_channel(pt, 10; h_s=h_s)[end]) <= 1e-10 # atol: as in (a)

    # (f) Rejected inputs, in both methods (B16): unordered or negative steps, and a time-dependent h_s
    @test_throws "Intervention time steps n must be ordered." process_tensor(pt, ρ_0, [20, 10])
    @test_throws "Intervention time steps n must be ordered." process_tensor(pt, [20, 10])
    @test_throws "Intervention time steps n must be non-negative." process_tensor(pt, ρ_0, [-1, 10])
    @test_throws "Intervention time steps n must be non-negative." process_tensor(pt, [-1, 10])
    @test_throws ErrorException process_tensor(pt, ρ_0, [10, 20]; h_s=t -> h_s)
    @test_throws ErrorException process_tensor(pt, [10, 20]; h_s=t -> h_s)
end
