# T27 (test_plan.md): the OrdinaryDiffEq backend of `local_channel` (`LocalChannelODE`).
# OrdinaryDiffEq is a weak dependency, installed by the test target: the file runs through `Pkg.test()`, or on its own
# in an environment that has OrdinaryDiffEq; test/runtests.jl skips it when OrdinaryDiffEq cannot be loaded.
# Loading OrdinaryDiffEq switches the default backend for the whole session (K2), so this file runs last in the suite
# and restores the backend at its end (D3).

using UniformTEMPO
using Test
using LinearAlgebra
using Random

t27_backend_before = UniformTEMPO.local_channel_default_backend[]
using OrdinaryDiffEq

@testset "T27: OrdinaryDiffEq backend for local_channel" begin
    try
        Random.seed!(27)

        # (a) Loading OrdinaryDiffEq switches the default backend from the midpoint rule to the ODE solver.
        @test t27_backend_before isa UniformTEMPO.LocalChannelBasic
        @test UniformTEMPO.local_channel_default_backend[] isa UniformTEMPO.LocalChannelODE

        # (b) One channel with a constant Hamiltonian: ρ ↦ WρW† with W = exp(-iHΔt), i.e. conj(W) ⊗ W on the
        # column-major vec(ρ). atol: Tsit5 default abstol 1e-6 (observed 3e-8).
        H = [1.0 0.5; 0.5 -1.0]
        W = exp(-im * H * 0.5)
        @test UniformTEMPO.local_channel((0.3, 0.8), t -> H) ≈ kron(conj(W), W) atol = 1e-6

        # (c) A qubit driven by a rotating field, h(t) = (ω0/2)σz + (Ω/2)(cos(ωt)σx + sin(ωt)σy): h(t) does not commute
        # with itself at different times, and the rotating frame gives the propagator in closed form,
        # U(t) = exp(-iωtσz/2) exp(-i[(ω0 - ω)σz + Ωσx]t/2).
        # With the trivial process tensor, evolve is the system dynamics alone.
        σx, σy, σz = [0 1; 1 0], [0 -im; im 0], [1 0; 0 -1]
        ω0, Ω, ω = 2.0, 1.0, 1.5
        h(t) = ω0 / 2 * σz + Ω / 2 * (cos(ω * t) * σx + sin(ω * t) * σy)
        U(t) = exp(-im * ω * t / 2 * σz) * exp(-im * ((ω0 - ω) * σz + Ω * σx) * t / 2)
        A = randn(ComplexF64, 2, 2)
        ρ0 = A * A' / tr(A * A')
        t_final = 5.0
        errors_basic = Float64[]
        for Δt in (0.2, 0.1, 0.05)
            n = round(Int, t_final / Δt)
            pt = UniformPTMPO(2, Δt)
            ρ_exact = [U(k * Δt) * ρ0 * U(k * Δt)' for k in 0:n]

            UniformTEMPO.local_channel_default_backend[] = UniformTEMPO.LocalChannelODE()
            ρ_ode = evolve(pt, ρ0, n; h_s=h)
            # Tsit5 default abstol 1e-6 (observed ≤ 1.1e-9): the ODE backend has no O(Δt²) error
            @test maximum(norm(ρ_ode[k] - ρ_exact[k]) for k in 1:n+1) <= 1e-6

            UniformTEMPO.local_channel_default_backend[] = UniformTEMPO.LocalChannelBasic()
            ρ_basic = evolve(pt, ρ0, n; h_s=h)
            push!(errors_basic, maximum(norm(ρ_basic[k] - ρ_exact[k]) for k in 1:n+1))
        end
        # the midpoint rule is second order: the error falls by 4 per halving of Δt (observed 3.99); the band allows
        # the O(Δt²) relative correction
        ratios = errors_basic[1:end-1] ./ errors_basic[2:end]
        @test all(3.8 .<= ratios .<= 4.2)
    finally
        # (d) restore the backend found before loading OrdinaryDiffEq, for any test that runs after this one
        UniformTEMPO.local_channel_default_backend[] = t27_backend_before
    end
    @test UniformTEMPO.local_channel_default_backend[] isa UniformTEMPO.LocalChannelBasic
end
