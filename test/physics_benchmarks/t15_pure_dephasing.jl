# T15 (test_plan.md): pure dephasing through the `uniTEMPO` → `evolve` pipeline, against the analytic decoherence.
# Runs on its own with `julia --project=. test/physics_benchmarks/t15_pure_dephasing.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

@testset "T15: Pure dephasing against analytic decoherence" begin
    # A qubit coupled to a Gaussian bath through s = σz, without system Hamiltonian. The populations are conserved and
    # the coherence decays as (e.g. Breuer & Petruccione, The Theory of Open Quantum Systems, OUP 2002, ch. 4)
    #     ρ₁₂(t) = ρ₁₂(0) exp(-4 Re Φ(t)),   Φ(t) = ∫₀ᵗ dt₁ ∫₀^t₁ dt₂ α(t₁ - t₂),
    # where 4 = (s₁ - s₂)² for the eigenvalues ±1 of σz. On these constant paths the η discretisation is exact at any
    # Δt, so there is no Trotter error: what remains is the SVD compression (tol) and the memory cutoff n_c.
    σz = [1 0; 0 -1]
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|, so that 2ρ₁₂(t) is the decoherence factor

    # (a) exponential bath of T01, α(t) = g² exp(-κ|t| - iΩt) with g = 0.5, κ = Ω = 1, closed form
    #     Φ(t) = g² [t/z - (1 - exp(-zt))/z²],   z = κ + iΩ.
    # N = 1000 steps (t ≤ 100) is far beyond the automatic memory cutoff (n_c = 128 to 256 here), so the evolution
    # runs mostly on the uniform part of the process tensor.
    g, κ, Ω = 0.5, 1.0, 1.0
    z = κ + im * Ω
    α_exp(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    Φ_exp(t) = g^2 * (t / z - (1 - exp(-z * t)) / z^2)
    # (b) zero-temperature Ohmic bath, J(ω) = a ω exp(-ω/ω_c), α(t) = ∫ J(ω) exp(-iωt) dω = a ω_c² / (1 + iω_c t)², with
    # a = 0.1, ω_c = 1. Then Φ(t) = a ln(1 + iω_c t) - i a ω_c t, so exp(-4 Re Φ(t)) = (1 + ω_c² t²)^(-2a).
    # Δt = 0.4 and t ≤ 10 (25 steps): at this power-law bath the error at fixed tol rises steeply as Δt shrinks
    # (K19 in test_plan.md, issue #3: 3e-3 at Δt = 0.1, tol = 1e-7), while at Δt = 0.4 it follows tol.
    a, ω_c = 0.1, 1.0
    α_ohm(t) = a * ω_c^2 / (1 + im * ω_c * t)^2
    coherence_ohm(t) = (1 + ω_c^2 * t^2)^(-2a)

    # Entries: bath correlation function, exact decoherence factor, Δt, number of steps N, SVD cutoffs tol, and the
    # coherence bound C·tol. C is set from the observed error with a margin, as the error follows tol with a prefactor
    # that tol does not fix: (a) 690, 1600 and 4500·tol (the error falls like tol^0.8), so C = 1e4; (b) 270 and 170·tol,
    # so C = 1e3.
    cases = (
        ("(a) exponential", α_exp, t -> exp(-4 * real(Φ_exp(t))), 0.1, 1000, (1e-7, 1e-9, 1e-11), 1e4),
        ("(b) Ohmic", α_ohm, coherence_ohm, 0.4, 25, (1e-7, 1e-9), 1e3),
    )
    for (label, bcf, coherence, Δt, N, tols, C) in cases
        @testset "$label" begin
            errors = Float64[]
            for tol in tols
                pt = uniTEMPO(σz, Δt, bcf, tol)
                ρ = evolve(pt, ρ0, N) # ρ[n + 1] is the state at t = nΔt
                @test length(ρ) == N + 1
                push!(errors, maximum(abs(2 * ρ[n+1][1, 2] - coherence(n * Δt)) for n in 0:N))
                @test errors[end] <= C * tol
                # The populations stay equal (the influence functional is symmetric under σz → -σz). Their difference
                # grows linearly in n at rounding level, at most 8e-14 per step (observed); bound 1e-12·n.
                @test all(abs(ρ[n+1][1, 1] - ρ[n+1][2, 2]) <= 1e-12 * n for n in 1:N)
                # The trace is not conserved exactly: it falls linearly in n, by (1 - λ) per step, with λ the leading
                # eigenvalue of a population block of q (K20, issue #9; observed 1 - λ = 8 to 19·tol). Bound 100·n·tol.
                @test all(abs(tr(ρ[n+1]) - 1) <= 100 * n * tol for n in 1:N)
                # ρ stays Hermitian only up to an error that tol does not set: it grows as tol falls and the bond
                # dimension grows (K20; cause not established), up to |ρ₁₂ - conj(ρ₂₁)| = 2.7e-9 in (b) at tol = 1e-9
                # (bond dimension 510). Bound 1e-8.
                @test maximum(abs(ρ[n+1][1, 2] - conj(ρ[n+1][2, 1])) for n in 0:N) <= 1e-8
            end
            # Convergence in tol: the error falls at least tenfold for each hundredfold decrease of tol
            # (observed factors 36 to 43 in (a), 160 in (b)).
            @test all(errors[2:end] .< errors[1:end-1] / 10)
        end
    end
end
