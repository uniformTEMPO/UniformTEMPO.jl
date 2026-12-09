# T17 (test_plan.md): `steadystate` on a `uniTEMPO` process tensor with a system Hamiltonian, for the spin-boson model
# of T16, against the exact steady state of the pseudomode model.
# Runs on its own with `julia --project=. test/physics_benchmarks/t17_steadystate_pseudomode.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T17: Steady state against the exact pseudomode steady state" begin
    Random.seed!(17) # the Krylov solver of steadystate starts from a random vector
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    # the model of T16: qubit coupled through σx to α(t) = g² exp(-κ|t| - iΩt), g = 0.5, κ = Ω = 1, with h_s
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    # tol = 1e-13 as in T16: the compression error then stays below the Richardson residual of (c)
    # (at 1e-12 it sets that residual: 3.3e-6 instead of 7.6e-8)
    tol = 1e-13
    bloch(ρ) = real.([tr(σx * ρ), tr(σy * ρ), tr(σz * ρ)])

    # Reference: the pseudomode model of T16 (one damped mode in the vacuum reproduces this bath exactly; Garraway,
    # Phys. Rev. A 55, 2290 (1997); Tamascelli et al., Phys. Rev. Lett. 120, 030402 (2018)),
    #     H = h_s ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a,   L = √(2κ) 1 ⊗ a,
    # whose steady state is the null vector of 𝓛, reduced to the qubit. N_b = 12 Fock states: the steady-state Bloch
    # vector differs from N_b = 16 by 1e-14.
    N_b = 12
    a = annihilation(N_b)
    H = kron(h_s, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    𝓛 = lindbladian(H, [sqrt(2κ) * kron(I(2), a)])
    null = nullspace(𝓛; atol=1e-10) # atol: the null singular value of 𝓛 is 9e-16, the next one 0.17
    @test size(null, 2) == 1 # unique steady state
    ρ_exact = ptrace_bath(reshape(null[:, 1], 2N_b, 2N_b), 2, N_b)
    ρ_exact /= tr(ρ_exact)
    r_exact = bloch(ρ_exact)

    Δts = (0.1, 0.05)
    r = Vector{Float64}[] # steady-state Bloch vectors for each Δt
    errors = Float64[]
    for Δt in Δts
        pt = uniTEMPO(σx, Δt, α, tol)
        ρ_ss = steadystate(pt; h_s=h_s)
        push!(r, bloch(ρ_ss))
        push!(errors, norm(r[end] - r_exact))
        # (a) the Trotter splitting of h_s and the bath shifts the steady state at O(Δt²): observed 0.0232·Δt²
        @test errors[end] <= 0.05 * Δt^2
        # (d) a density matrix: Hermitian up to the error of K20 (observed 6e-11 and 2e-9), and positive (smallest
        # eigenvalue 0.228). The trace is 1 by construction.
        @test norm(ρ_ss - ρ_ss') <= 1e-8
        @test minimum(eigvals(Hermitian(ρ_ss))) >= 0
        # (e) exact diagonalisation of q gives the same state: at most 6e-11 at Δt = 0.1 and 6.4e-10 at Δt = 0.05 over
        # seeds 1–20 (the Krylov residual 1e-12 over the gap of q, which shrinks with Δt)
        @test norm(steadystate(pt; h_s=h_s, ED=true) - ρ_ss) <= 1e-8
        # (f) evolve from |+⟩⟨+| relaxes to the same state at the same Δt, without Trotter error between the two.
        # At t = 80 the transient is gone (2e-7 left at t = 40); ρ(t) is divided by its trace, which drifts (K20,
        # 1e-8 here). The difference is the Krylov error of ρ_ss (at most 6.4e-10 over seeds 1–20; 2e-13 against ED).
        N = round(Int, 80 / Δt)
        ρ_N = evolve(pt, [0.5 0.5; 0.5 0.5], N; h_s=h_s)[end]
        @test norm(ρ_N / tr(ρ_N) - ρ_ss) <= 1e-8
    end
    # (b) halving Δt divides a Δt² error by 4: observed 4.004
    @test 3.9 <= errors[1] / errors[2] <= 4.1
    # (c) Richardson extrapolation (4 r(Δt/2) - r(Δt))/3 removes the Δt² term: the remainder is 7.6e-8, 1/760 of the
    # Δt = 0.05 error. Bound a hundredth of that error.
    @test norm((4 * r[2] - r[1]) / 3 - r_exact) <= errors[2] / 100
end
