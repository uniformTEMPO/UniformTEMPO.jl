# T22 (test_plan.md): Jaynes–Cummings coupling to a thermal damped mode, through multi-operator `uniTEMPO` with two
# non-commuting coupling operators and a matrix-valued bath correlation function, against the exact GKSL model of
# qubit and mode (mirrors examples/jaynes_cummings.jl; multi-operator scheme of Link, arXiv:2603.23432, Fig. 1 there).
# Runs on its own with `julia --project=. test/physics_benchmarks/t22_jaynes_cummings_thermal.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T22: Jaynes–Cummings model with a thermal mode" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    σm = (σx - im * σy) / 2 # σ₋
    γ, Ω, g, n̄ = 2.0, 2.0, 1.0, 0.25
    h_s = 0.5σx
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    t_max = 5
    bloch(ρ) = real.([tr(σx * ρ), tr(σy * ρ), tr(σz * ρ)])

    # The coupling g(σ₋ ⊗ a† + σ₊ ⊗ a) = σx ⊗ B₁ + σy ⊗ B₂ with B₁ = g(a + a†)/2, B₂ = ig(a - a†)/2. For a mode damped
    # by L₁ = √(2γ(1 + n̄)) a and L₂ = √(2γn̄) a†, in its thermal state, ⟨a(t)a†⟩ = (1 + n̄) e^{-γt-iΩt} and
    # ⟨a†(t)a⟩ = n̄ e^{-γt+iΩt} (quantum regression), so ⟨B_i(t)B_j⟩ = α(t)[i, j] below.
    α₀(t) = g^2 * (1 + n̄) * exp(-γ * abs(t) - im * Ω * t) + g^2 * n̄ * exp(-γ * abs(t) + im * Ω * t)
    α₁(t) = g^2 * (1 + n̄) * exp(-γ * abs(t) - im * Ω * t) - g^2 * n̄ * exp(-γ * abs(t) + im * Ω * t)
    bcf(t) = [α₀(t) -im*α₁(t); im*α₁(t) α₀(t)] / 4
    # tol = 1e-12: the error ratio of (b) is 3.849, 3.885 and 3.886 at tol = 1e-11, 1e-12 and 1e-13, so the
    # compression no longer contributes at 1e-12
    tol = 1e-12

    # Reference: the exact model of qubit and mode, H = h_s ⊗ 1 + g(σ₋ ⊗ a† + σ₊ ⊗ a) + Ω 1 ⊗ a†a with L₁, L₂, the
    # mode starting in the thermal state p_k = n̄^k/(1 + n̄)^(k+1). N_b = 20 Fock states: the Bloch vector differs from
    # N_b = 25 by 1.4e-12 for t ≤ 5 (from N_b = 15 by 3e-9).
    N_b = 20
    a = annihilation(N_b)
    H = kron(h_s, I(N_b)) + g * (kron(σm, a') + kron(σm', a)) + Ω * kron(I(2), a' * a)
    𝓛 = lindbladian(H, [sqrt(2γ * (1 + n̄)) * kron(I(2), a), sqrt(2γ * n̄) * kron(I(2), a')])
    p = [n̄^k / (1 + n̄)^(k + 1) for k in 0:N_b-1]
    ρ_th = diagm(complex(p / sum(p)))
    # exact Bloch vectors on the grid t = 0.05k of the finer step
    δ = 0.05
    P = exp(𝓛 * δ)
    v = vec(kron(ρ0, ρ_th))
    r_exact = Vector{Float64}[]
    for k in 0:round(Int, t_max / δ)
        push!(r_exact, bloch(ptrace_bath(reshape(v, 2N_b, 2N_b), 2, N_b)))
        v = P * v
    end

    # uniTEMPO with σx and σy (non-commuting: second-order splitting of the two couplings inside each step), then
    # evolve with h_s, at Δt = 0.1 and Δt/2 = 0.05.
    Δts = (0.1, 0.05)
    r = Vector{Vector{Float64}}[] # Bloch vectors for each Δt, at t = nΔt
    errors = Float64[] # maximum Bloch-vector error over t ≤ 5, for each Δt
    for Δt in Δts
        N = round(Int, t_max / Δt)
        stride = round(Int, Δt / δ)
        pt = uniTEMPO([σx, σy], Δt, bcf, tol)
        ρ = evolve(pt, ρ0, N; h_s=h_s) # ρ[n + 1] is the state at t = nΔt
        push!(r, bloch.(ρ))
        push!(errors, maximum(norm(r[end][n+1] - r_exact[stride*n+1]) for n in 0:N))
        # (a) Trotter error O(Δt²): observed 0.0678·Δt² at Δt = 0.1 and 0.0698·Δt² at Δt = 0.05
        @test errors[end] <= 0.1 * Δt^2
        # (d) the trace drifts linearly in n (K20, issue #9): observed 4 and 7·tol per step. Bound 1e3·n·tol.
        @test all(abs(tr(ρ[n+1]) - 1) <= 1e3 * n * tol for n in 1:N)
        # (e) positivity: smallest eigenvalue for t > 0 observed 9e-4; -1e-10 allows for rounding. Hermitian(ρ) reads
        # the upper triangle, which is enough as ρ is Hermitian to ~1e-8 (K20).
        @test minimum(minimum(eigvals(Hermitian(x))) for x in ρ) >= -1e-10
    end
    # (b) halving Δt divides a Δt² error by 4; observed 3.886, as a Δt⁴ term of about -0.27·Δt⁴ (see (c)) lowers it.
    # The plan allows [3, 5]; the band [3.7, 4.3] still rejects a first-order error (ratio 2).
    @test 3.7 <= errors[1] / errors[2] <= 4.3
    # (c) Richardson extrapolation (4 r(Δt/2) - r(Δt))/3 removes the Δt² term, on the common grid t = 0.1n. The
    # remainder (observed 8.3e-6, 1/21 of the Δt = 0.05 error) is the next order in Δt; bound a tenth of that error.
    residual = maximum(norm((4 * r[2][2n+1] - r[1][n+1]) / 3 - r_exact[2n+1]) for n in 0:round(Int, t_max / Δts[1]))
    @test residual <= errors[2] / 10
end
