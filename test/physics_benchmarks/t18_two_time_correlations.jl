# T18 (test_plan.md): `two_point_correlations` in its transient and stationary forms, with a constant and a
# time-dependent `h_s`, and with an operator given as a superoperator, on the model of T16 against the exact two-time
# correlations of the pseudomode (quantum regression).
# Runs on its own with `julia --project=. test/physics_benchmarks/t18_two_time_correlations.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T18: Two-time correlations against the quantum regression theorem" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    σm = [0 0; 1 0] # σ⁻, non-Hermitian
    # the model of T16: qubit coupled through σx to a bath with α(t) = g² exp(-κ|t| - iΩt), g = 0.5, κ = Ω = 1
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    f(t) = 0.3 * sin(1.5t)
    h_t(t) = h_s + f(t) * σz # time-dependent Hamiltonian for (d)
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    s, t_max = 2.0, 10.0 # o₁ acts at time s; c(t) = ⟨o₂(s + t) o₁(s)⟩ for 0 ≤ t ≤ t_max
    tol = 1e-13 # as in T16

    # Reference: the pseudomode of T16, H = h_s ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    # The two-time correlations follow from quantum regression, c(t) = Tr[(o₂ ⊗ 1) e^{𝓛t} (o₁ ⊗ 1) e^{𝓛s} ρ(0)],
    # with plain linear algebra on the joint state. N_b = 12: the references change by 1.6e-14 at N_b = 14.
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
    # exact c(t) on the grid t = 0.05k of the finer step
    δ = 0.05
    n_t = round(Int, t_max / δ)
    P = exp(𝓛 * δ)
    v_s = P^round(Int, s / δ) * vec(kron(ρ0, ρ_vac)) # joint state at time s
    v_ss = nullspace(𝓛)[:, 1] # joint steady state
    v_ss /= trace * v_ss
    c_exact = Dict{String,Vector{ComplexF64}}()
    for (name, x) in (("transient", left(σx) * v_s), ("right-acting", right(σm) * v_s), ("stationary", left(σx) * v_ss))
        c_exact[name] = ComplexF64[]
        for k in 0:n_t
            push!(c_exact[name], trace * left(σz) * x)
            x = P * x
        end
    end
    # (d) with h_t the generator is 𝓛 + f(t)𝓥: fourth-order Runge–Kutta at step 1e-3 (changes by 5.5e-13 at step 2e-3)
    𝓥 = -im * (left(σz) - right(σz))
    F(τ, x) = 𝓛 * x + f(τ) * (𝓥 * x)
    h_rk = 1e-3
    k_s, n_rk = round(Int, s / h_rk), round(Int, δ / h_rk)
    c_exact["time-dependent"] = ComplexF64[]
    v = vec(kron(ρ0, ρ_vac))
    for k in 1:(k_s+n_t*n_rk)
        τ = (k - 1) * h_rk
        k1 = F(τ, v)
        k2 = F(τ + h_rk / 2, v + h_rk / 2 * k1)
        k3 = F(τ + h_rk / 2, v + h_rk / 2 * k2)
        k4 = F(τ + h_rk, v + h_rk * k3)
        v = v + h_rk / 6 * (k1 + 2k2 + 2k3 + k4)
        k == k_s && (v = left(σx) * v) # o₁ acts at s
        k >= k_s && (k - k_s) % n_rk == 0 && push!(c_exact["time-dependent"], trace * left(σz) * v)
    end

    # uniTEMPO + two_point_correlations at Δt = 0.1 and 0.05, with o₁ = σx and o₂ = σz:
    # (a) transient, (b) stationary, (c) o₁ = σ⁻ acting from the right, given as the superoperator ρ ↦ ρσ⁻ (with a
    # Hermitian o₁ the right-acting result is only the complex conjugate of the left-acting one), (d) time-dependent h_s.
    Δts = (0.1, 0.05)
    errors = Dict(name => Float64[] for name in keys(c_exact)) # maximum error over t ≤ t_max, for each Δt
    for Δt in Δts
        pt = uniTEMPO(σx, Δt, α, tol)
        n_1, n_2 = round(Int, s / Δt), round(Int, t_max / Δt)
        stride = round(Int, Δt / δ)
        c = Dict(
            "transient" => two_point_correlations(pt, ρ0, n_1, n_2, σx, σz; h_s=h_s),
            "stationary" => two_point_correlations(pt, n_2, σx, σz; h_s=h_s),
            "right-acting" => two_point_correlations(pt, ρ0, n_1, n_2, kron(transpose(σm), I(2)), σz; h_s=h_s),
            "time-dependent" => two_point_correlations(pt, ρ0, n_1, n_2, σx, σz; h_s=h_t))
        for name in keys(c_exact)
            push!(errors[name], maximum(abs(c[name][n+1] - c_exact[name][stride*n+1]) for n in 0:n_2))
        end
        # Trotter error O(Δt²), as in T16: observed 0.044·Δt² (a), 0.032·Δt² (b), 0.043·Δt² (c), 0.055·Δt² (d)
        @test errors["transient"][end] <= 0.1 * Δt^2
        @test errors["stationary"][end] <= 0.1 * Δt^2
        @test errors["right-acting"][end] <= 0.1 * Δt^2
        @test errors["time-dependent"][end] <= 0.1 * Δt^2
        # (e) h_s given as a constant function goes through the time-dependent method, with the same splitting:
        # floating point only (observed 3e-15 and 9e-15)
        @test two_point_correlations(pt, ρ0, n_1, n_2, σx, σz; h_s=t -> h_s) ≈ c["transient"] atol = 1e-12
    end
    # halving Δt divides a Δt² error by 4: observed 3.992 to 4.002 (band as in T16)
    for name in keys(errors)
        @test 3.9 <= errors[name][1] / errors[name][2] <= 4.1
    end
end
