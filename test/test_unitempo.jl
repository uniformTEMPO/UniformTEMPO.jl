using UniformTEMPO
using Test
using Random
Random.seed!(1234)

bcf(t) = exp(-abs(t) - im * t)
s = [1 0; 0 -1]
delta_t = 0.1
pt = uniTEMPO(s, delta_t, bcf, 1e-9)
pt2 = uniTEMPO([s], delta_t, t->bcf(t)*ones(1,1), 1e-9)
pt3 = uniTEMPO([s], delta_t, t->bcf(t)*ones(1,1), 1e-9; low_rank_svd=true, auto_nc=false, n_c=512)

# check trivial path accuracy
path = fill(1, 100)
ex_val = UniformTEMPO.exact_gaussian_influence(s, delta_t, bcf, path)
@test ex_val ≈ 1
@test isapprox(pt(path), 1, atol=1e-4)

# check single path accuracy
path = rand(1:4, 100)
ex_val = UniformTEMPO.exact_gaussian_influence(s, delta_t, bcf, path)
@test isapprox(pt(path), ex_val, atol=1e-4)
@test isapprox(pt(path), pt2(path), atol=1e-6)
@test isapprox(pt(path), pt3(path), atol=1e-6)

# check degeneracy filter
s_vals = rand(200)
s_vals[4] = s_vals[10] # add degeneracy 
filter, s_red = UniformTEMPO.degeneracy_filter(s_vals)
@test isapprox((transpose(s_red)*filter)[:], s_vals; atol=1e-8)
@test size(filter, 1) <= 199

# check commuting operator check
s1 = Float32.([1 0; 0 -1])
s2 = Float32.([10 0; 0 1])
s3 = s1
@test UniformTEMPO.check_commuting([s1 .+ 1f-6, s2, s3]; ftype=Float32)
@test !UniformTEMPO.check_commuting([s1 .+ 1f-4, s2, s3]; ftype=Float32)
s1 = ([0 10; -10 0]) * 1e5
s2 = ([0 10im; -10im 0]) * 1e5
@test UniformTEMPO.check_commuting([s1, s2 .+ 1e-13]; ftype=Float64)
@test !UniformTEMPO.check_commuting([s1, s2 .+ 1e-5]; ftype=Float64)

@testset "T01: compute_η and exact_gaussian_influence against closed forms" begin
    # Exponential bath correlation function α(τ) = g² exp(-zτ) for τ ≥ 0, with z = κ + iΩ.
    # Its time integrals are elementary, which gives every tile of η in closed form, and
    # Φ(t) = ∫₀^t dt₁ ∫₀^t₁ dt₂ α(t₁ - t₂) = g² [t/z - (1 - exp(-zt))/z²].
    g, κ, Ω = 0.5, 1.0, 1.0
    z = κ + im * Ω
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    Φ(t) = g^2 * (t / z - (1 - exp(-z * t)) / z^2)
    n = 50

    # Error bound for the influence functional: each η tile is accurate to 1e-7 in its real and its
    # imaginary part (hcubature abstol), the exponent sums n(n+1)/2 tiles with prefactors
    # |s_diff|, |s_sum| ≤ 2 (σz), so |Δexponent| ≤ 4 * 2e-7 * n(n+1)/2, the relative error of exp(exponent).
    rtol_influence = 4 * 2e-7 * n * (n + 1) / 2

    σz = [1 0; 0 -1]
    P1 = [1 0; 0 0]

    for Δt in (0.1, 0.05, 0.01)
        η = UniformTEMPO.compute_η(α, Δt, n)
        @test length(η) == n + 1

        # diagonal (triangle) tile η[1] = Φ(Δt);
        # square tiles η[k] = ∫_{(k-1)Δt}^{kΔt} dt₁ ∫₀^Δt dt₂ α(t₁ - t₂) for k ≥ 2
        η_1 = Φ(Δt)
        η_k = [g^2 * (1 - exp(-z * Δt))^2 * exp(-z * (k - 2) * Δt) / z^2 for k in 2:n+1]

        # atol 1e-7: abstol of the hcubature calls in compute_η, for real and imaginary part separately
        @test abs(real(η[1] - η_1)) <= 1e-7
        @test abs(imag(η[1] - η_1)) <= 1e-7
        @test maximum(abs.(real.(η[2:end] - η_k))) <= 1e-7
        @test maximum(abs.(imag.(η[2:end] - η_k))) <= 1e-7

        # rtol 1e-8: Cubature's default relative tolerance. The diagonal tile misses it at small Δt
        # (relative error 3.6e-5 at Δt = 0.1, 2.4e-3 at Δt = 0.01), see B03 and
        # https://github.com/uniformTEMPO/UniformTEMPO.jl/issues/3
        @test_broken isapprox(η[1], η_1, rtol=1e-8)

        # Influence functional along constant paths of the density matrix element ρ[i, j],
        # path index μ = i + (j - 1) * 2, over t = nΔt.
        t = n * Δt

        # pure dephasing with s = σz: coherence decays as exp(-4 Re Φ(t)), populations are untouched
        @test isapprox(UniformTEMPO.exact_gaussian_influence(σz, Δt, α, fill(3, n)), exp(-4 * real(Φ(t))), rtol=rtol_influence)
        @test UniformTEMPO.exact_gaussian_influence(σz, Δt, α, fill(1, n)) == 1 # exponent is exactly zero
        @test UniformTEMPO.exact_gaussian_influence(σz, Δt, α, fill(4, n)) == 1

        # s = |1⟩⟨1|: s_diff = s_sum = 1 on the coherence, so the full complex Φ enters, exp(-Φ(t)).
        # This is the only constant path that probes the imaginary (dissipative) part of η.
        @test isapprox(UniformTEMPO.exact_gaussian_influence(P1, Δt, α, fill(3, n)), exp(-Φ(t)), rtol=rtol_influence)

        # s = σz, system in ρ[1,1] up to t₁ and in the coherence ρ[1,2] afterwards. The earlier population
        # displaces the bath, so the coherence picks up the phase -4i Im of the rectangle
        # ∫_{t₁}^t dt₁' ∫₀^{t₁} dt₂ α = Φ(t) - Φ(t₁) - Φ(t - t₁), besides the decay exp(-4 Re Φ(t - t₁)).
        n_1 = n ÷ 2
        t_1 = n_1 * Δt
        path = [fill(1, n_1); fill(3, n - n_1)]
        reference = exp(-4 * real(Φ(t - t_1)) - 4im * imag(Φ(t) - Φ(t_1) - Φ(t - t_1)))
        @test isapprox(UniformTEMPO.exact_gaussian_influence(σz, Δt, α, path), reference, rtol=rtol_influence)
    end
end
