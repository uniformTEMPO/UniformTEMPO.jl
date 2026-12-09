# T19 (test_plan.md): `two_point_correlations_fourier` in its stationary and transient forms, and `susceptibility`, on the
# model of T16 against the exact resolvent of the pseudomode.
# Runs on its own with `julia --project=. test/physics_benchmarks/t19_fourier_correlations.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T19: Two-point Fourier correlations and susceptibility against the exact resolvent" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    # the model of T16: qubit coupled through σx to a bath with α(t) = g² exp(-κ|t| - iΩt), g = 0.5, κ = Ω = 1
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    tol = 1e-13 # as in T16
    # 50 frequencies in [-5, 5]; 0 is not on the grid (smallest |ω| = 0.10), where the steady-state mode has its pole
    ω = collect(range(-5, 5, length=50))

    # Reference: the pseudomode of T16, H = h_s ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    # In the package convention (∫₀^∞ dt e^{+iωt}, see two_point_correlations_fourier), the half-sided transform of
    # c(t) = Tr[(o₂ ⊗ 1) e^{𝓛t} (o₁ ⊗ 1) v] is C(ω) = -Tr[(o₂ ⊗ 1) (𝓛 + iω)⁻¹ (o₁ ⊗ 1) v], and the susceptibility is
    # χ(ω) = -i Tr[(o₂ ⊗ 1) (𝓛 + iω)⁻¹ [o₁ ⊗ 1, ρ_ss]] (test_plan.md, section 3). N_b = 12: the references change by
    # 6e-14 at N_b = 14.
    N_b = 12
    D = 2N_b
    a = annihilation(N_b)
    H = kron(h_s, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    𝓛 = lindbladian(H, [sqrt(2κ) * kron(I(2), a)])
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    left(o) = kron(I(D), kron(o, I(N_b))) # system operator acting from the left on the vectorised joint state
    right(o) = kron(transpose(kron(o, I(N_b))), I(D)) # and from the right
    trace = vec(Matrix(I, D, D))'
    v_ss = nullspace(𝓛)[:, 1] # joint steady state
    v_ss /= trace * v_ss
    v_0 = vec(kron(ρ0, ρ_vac)) # joint initial state of the transient form
    C_exact(v, O_1, o_2) = [-(trace * left(o_2) * ((𝓛 + im * w * I) \ (O_1 * v))) for w in ω]
    exact = Dict(
        "stationary" => C_exact(v_ss, left(σx), σz),
        "transient" => C_exact(v_0, left(σx), σz),
        "susceptibility" => im * C_exact(v_ss, left(σx) - right(σx), σx))

    # uniTEMPO at Δt = 0.1 and 0.05. The package transforms with the generator log(q)/Δt of the transfer matrix, which
    # differs from 𝓛 by the Trotter splitting of h_s and the bath, O(Δt²).
    Δts = (0.1, 0.05)
    errors = Dict(name => Float64[] for name in keys(exact)) # maximum error over the grid, for each Δt
    for Δt in Δts
        pt = uniTEMPO(σx, Δt, α, tol)
        c = Dict(
            "stationary" => two_point_correlations_fourier(pt, σx, σz, ω; h_s=h_s),
            "transient" => two_point_correlations_fourier(pt, ρ0, σx, σz, ω; h_s=h_s),
            "susceptibility" => susceptibility(pt, σx, σx, ω; h_s=h_s))
        for name in keys(exact)
            push!(errors[name], maximum(abs.(c[name] - exact[name])))
        end
        # Trotter error O(Δt²): observed 0.207·Δt² (stationary), 0.116·Δt² (transient), 0.210·Δt² (susceptibility),
        # with max |C| ≈ 2.5
        @test errors["stationary"][end] <= 0.4 * Δt^2
        @test errors["transient"][end] <= 0.4 * Δt^2
        @test errors["susceptibility"][end] <= 0.4 * Δt^2
    end
    # halving Δt divides a Δt² error by 4: observed 3.995 to 4.004 (band as in T16)
    for name in keys(errors)
        @test 3.9 <= errors[name][1] / errors[name][2] <= 4.1
    end
end
