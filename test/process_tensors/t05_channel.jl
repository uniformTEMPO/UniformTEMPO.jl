# T05 (test_plan.md): the dynamical maps of `channel` and their Choi states from `choi_channel`.
# Runs on its own with `julia --project=. test/process_tensors/t05_channel.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T05: channel and choi_channel" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    d, Δt, n = 2, 0.1, 50
    # Qubit + damped pseudomode (the T02(b) model, with 0.2σz + 0.4σy inside the system-bath Hamiltonian):
    # H = h ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    a = annihilation(N_b)
    H_sb = kron(0.2σz + 0.4σy, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)
    # basis matrices E_μ = |k⟩⟨l| with μ = k + (l - 1)d, the column-major index of vec(ρ)
    basis = [zeros(ComplexF64, d, d) for μ in 1:d^2]
    for μ in 1:d^2
        basis[μ][μ] = 1
    end
    ω = 2.0
    h(t) = 0.5cos(ω * t) * σx

    # (a) No h_s: the exact reduced map ρ ↦ Tr_B[exp(𝓛kΔt)(ρ ⊗ |0⟩⟨0|)], with 𝓛 built in exact_references.jl
    𝓛 = lindbladian(H_sb, [L])
    Φ_t = channel(pt, n)
    @test length(Φ_t) == n + 1
    Φ_exact = [superoperator(ρ -> ptrace_bath(reshape(exp(𝓛 * k * Δt) * vec(kron(ρ, ρ_vac)), d * N_b, d * N_b), d, N_b), d) for k in 0:n]
    # atol 1e-10: the propagator is exact (no Trotter splitting, h is inside the GKSL generator), as in T02
    @test maximum(norm(Φ_t[k] - Φ_exact[k]) for k in 1:n+1) <= 1e-10

    # (b) constant and (c) time-dependent h_s: Φ_t[k] is the matrix of the map ρ ↦ evolve(pt, ρ, n; h_s)[k]
    # (validated in T02–T04). evolve is linear and accepts any d × d matrix, so column μ is vec(evolve(pt, E_μ, n; h_s)[k]).
    for h_s in (0.5σx, h)
        Φ_t = channel(pt, n; h_s=h_s)
        ρ_t = [evolve(pt, E, n; h_s=h_s) for E in basis]
        Φ_evolve = [reduce(hcat, [vec(ρ_t[μ][k]) for μ in 1:d^2]) for k in 1:n+1]
        # atol 1e-10: the same matrix products in a different order, floating-point rounding only
        @test maximum(norm(Φ_t[k] - Φ_evolve[k]) for k in 1:n+1) <= 1e-10
    end
    # a function returning a constant matrix gives the same maps as the matrix
    Φ_matrix = channel(pt, n; h_s=0.5σx)
    Φ_function = channel(pt, n; h_s=t -> 0.5σx)
    @test maximum(norm(Φ_function[k] - Φ_matrix[k]) for k in 1:n+1) <= 1e-10 # atol: as above

    # choi_channel, for (a)–(c): the Choi state of each map, by its definition and as a CPTP map
    for h_s in (nothing, 0.5σx, h)
        Φ_t = channel(pt, n; h_s=h_s)
        C_t = choi_channel(pt, n; h_s=h_s)
        @test length(C_t) == n + 1
        # C = (1/d) Σ_kl |k⟩⟨l| ⊗ Φ(|k⟩⟨l|), input in the first kron factor, output in the second
        C_definition = [sum(kron(E, reshape(Φ * vec(E), d, d)) for E in basis) / d for Φ in Φ_t]
        # atol 1e-10: a reordering of the same numbers, exact up to rounding
        @test maximum(norm(C_t[k] - C_definition[k]) for k in 1:n+1) <= 1e-10
        # Hermitian, positive semidefinite, unit trace, and the output traced out leaves I/d (trace preservation).
        # atol 1e-10: each map is exactly CPTP (unitary half steps and a GKSL step), so only rounding enters.
        @test maximum(norm(C - C') for C in C_t) <= 1e-10
        @test minimum(minimum(eigvals(Hermitian(C))) for C in C_t) >= -1e-10
        @test maximum(abs(tr(C) - 1) for C in C_t) <= 1e-10
        @test maximum(norm(ptrace_bath(C, d, d) - I / d) for C in C_t) <= 1e-10 # traces out the second kron factor
    end

    # h_s must return a matrix of the system dimension
    @test_throws "Function h_s must return a matrix." channel(pt, n; h_s=t -> 1.0)
    @test_throws "Hamiltonian has invalid shape." channel(pt, n; h_s=t -> zeros(3, 3))
    # a time-dependent h_s is passed as a keyword only; the positional method is internal (C8)
    @test_throws MethodError channel(pt, n, h)
end
