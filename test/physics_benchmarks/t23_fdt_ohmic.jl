# T23 (test_plan.md): `susceptibility` and `two_point_correlations_fourier` in thermal equilibrium, checked with the
# fluctuation–dissipation theorem and detailed balance, for the spin-boson model with a thermal Ohmic bath (mirrors
# examples/spin_boson_fdt.jl).
# Runs on its own with `julia --project=. test/physics_benchmarks/t23_fdt_ohmic.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using SpecialFunctions: gamma, zeta

@testset "T23: Fluctuation–dissipation theorem for a thermal Ohmic bath" begin
    σx = [0 1; 1 0]
    σz = [1 0; 0 -1]
    # The example: coupling σx, h_s = σz, Ohmic spectral density (s = 1) with coupling a = 0.2 and cutoff ω_c = 5, at
    # β = 1. Its BCF, the zero-temperature part plus the thermal part:
    #     α(t) = (a/π) Γ(s+1) (ω_c/(1 + iω_c t))^{s+1} + (2a/(πβ^{s+1})) Γ(s+1) Re ζ(s+1, (1 + βω_c + iω_c t)/(βω_c)).
    s, a, ω_c, β = 1, 0.2, 5, 1
    α(t) = a / π * gamma(s + 1) * (ω_c / (1 + im * ω_c * t))^(s + 1) +
           2a / (π * β^(s + 1)) * gamma(s + 1) * real(zeta(s + 1, (1 + β * ω_c + im * ω_c * t) / (β * ω_c)))
    h_s = σz
    tol = 1e-9
    n_B(w) = 1 / (exp(β * w) - 1)
    # 0.5 ≤ |ω| ≤ 5. Close to ω = 0 lie the pole of the steady-state mode and the divergence of n_B, which amplify the
    # rounding of the eigendecomposition (its eigenvector matrix has a condition number ~1e11 here).
    ω_pos = collect(range(0.5, 5, length=19))
    ω = [-reverse(ω_pos); ω_pos]

    # The relations, in the package convention C(ω) = ∫₀^∞ dt e^{+iωt} c(t) (two_point_correlations_fourier), for
    # c(t) = ⟨A(t)A(0)⟩ in equilibrium with A = σx Hermitian:
    # - c(-t) = c(t)*, so the spectrum S(ω) = ∫ dt e^{iωt} c(t) over all t is 2 Re C(ω).
    # - Detailed balance (KMS): S(ω) has weight p_m |A_mn|² at ω = E_n - E_m, so S(-ω) = e^{-βω} S(ω).
    # - χ(t) = iΘ(t)⟨[A(t), A]⟩ = iΘ(t)(c(t) - c(-t)) is real, and Im χ(ω) = (S(ω) - S(-ω))/2 = S(ω)(1 - e^{-βω})/2.
    # Together: the fluctuation–dissipation theorem S(ω) = 2(n_B(ω) + 1) Im χ(ω), at +ω.
    # They hold for the exact dynamics of system and bath in equilibrium; uniTEMPO leaves the Trotter splitting and the
    # compression at tol. (examples/spin_boson_fdt.jl evaluates both sides at -ω, where they differ by ~5: B35.)
    deviations = Float64[]
    for Δt in (0.1, 0.05)
        pt = uniTEMPO(σx, Δt, α, tol)
        S = 2 * real.(two_point_correlations_fourier(pt, σx, σx, ω; h_s=h_s))
        χ = susceptibility(pt, σx, σx, ω; h_s=h_s)
        push!(deviations, maximum(abs.(S - 2 * (n_B.(ω) .+ 1) .* imag.(χ))))
        # max S ≈ 4.6; observed 3.3e-5 (Δt = 0.1) and 9.0e-6 (Δt = 0.05) for the fluctuation–dissipation theorem, and
        # 1.7e-5 and 7.7e-6 for detailed balance. Bound 1e-4.
        @test deviations[end] <= 1e-4
        n = length(ω_pos)
        S_neg, S_pos = reverse(S[1:n]), S[n+1:end] # S(-ω) and S(ω) for ω in ω_pos
        @test maximum(abs.(S_neg - exp.(-β * ω_pos) .* S_pos)) <= 1e-4
        # both sides are not trivially small: the absorption peak near ω = 2 (the splitting of h_s)
        @test maximum(S) >= 1
    end
    # the deviation shrinks with Δt (observed by 3.7)
    @test deviations[2] <= deviations[1] / 2
end
