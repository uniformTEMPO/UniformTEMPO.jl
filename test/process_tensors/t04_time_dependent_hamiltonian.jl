# T04 (test_plan.md): `evolve` with a time-dependent system Hamiltonian, passed as the keyword h_s = t -> h(t).
# Runs on its own with `julia --project=. test/process_tensors/t04_time_dependent_hamiltonian.jl`, or through test/runtests.jl.
# OrdinaryDiffEq is not loaded here: it would switch the local_channel backend for the whole session (K2, D3),
# and this test checks the basic midpoint backend.

using UniformTEMPO
using Test
using LinearAlgebra
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T04: evolve with a time-dependent Hamiltonian converges at second order" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    ρ_0 = ComplexF64[1 0; 0 0]

    # (a) Trivial process tensor and h(t) = (1 + cos ωt) σx, which commutes with itself at all times, so that
    # U(t) = exp(-i σx ∫₀ᵗ (1 + cos ωτ) dτ) = exp(-i σx (t + sin(ωt)/ω)).
    # evolve evaluates h at the midpoint of each half step (basic local_channel): global error O(Δt²).
    ω, t = 2.0, 5.0
    h(τ) = (1 + cos(ω * τ)) * σx
    U(τ) = exp(-im * σx * (τ + sin(ω * τ) / ω))
    errors = Float64[]
    for Δt in (0.1, 0.05, 0.025)
        n = round(Int, t / Δt)
        ρ_t = evolve(UniformPTMPO(2, Δt), ρ_0, n; h_s=h)
        push!(errors, maximum(norm(ρ_t[k+1] - U(k * Δt) * ρ_0 * U(k * Δt)') for k in 0:n))
    end
    # second order: halving Δt divides the error by 4 (first order would give 2); two ratios rule out a constant offset
    @test 3 <= errors[1] / errors[2] <= 5
    @test 3 <= errors[2] / errors[3] <= 5

    # (c) A function returning a constant matrix gives the same dynamics as the matrix: two half-step channels
    # around the process tensor equal the symmetric splitting of include_system_hamiltonian.
    # The process tensor is nontrivial (qubit + damped pseudomode, mode in the vacuum), so that the order of
    # the half steps around it matters.
    Δt, n = 0.1, 50
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 4
    a = annihilation(N_b)
    H_b = g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_b, [L], ρ_vac)
    h_0 = 0.2σz + 0.4σy
    ρ_matrix = evolve(pt, ρ_0, n; h_s=h_0)
    ρ_function = evolve(pt, ρ_0, n; h_s=τ -> h_0)
    # atol 1e-10: the same matrix products grouped differently, so they differ by floating-point rounding only
    @test maximum(norm(ρ_function[k] - ρ_matrix[k]) for k in 1:n+1) <= 1e-10
    full_matrix = evolve(pt, ρ_0, n; h_s=h_0, return_full=true)
    full_function = evolve(pt, ρ_0, n; h_s=τ -> h_0, return_full=true)
    @test norm(full_function - full_matrix) <= 1e-10 # atol: as above

    # h_s must return a matrix of the system dimension
    @test_throws "Function h_s must return a matrix." evolve(pt, ρ_0, n; h_s=τ -> 1.0)
    @test_throws "Hamiltonian has invalid shape." evolve(pt, ρ_0, n; h_s=τ -> zeros(3, 3))
    # a time-dependent h_s is passed as a keyword only; the positional method is internal (C8)
    @test_throws MethodError evolve(pt, ρ_0, n, τ -> h_0)
end
