# T20 (test_plan.md): `three_point_correlations_fourier` and `four_point_correlations_fourier`, stationary and transient,
# on the model of T16 against the exact resolvent of the pseudomode (mirrors examples/multi_time_correlations_fourier.jl).
# Runs on its own with `julia --project=. test/physics_benchmarks/t20_multi_time_fourier.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T20: Three- and four-point Fourier correlations against the exact resolvent" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    σm = [0 0; 1 0] # σ⁻
    # the model of T16: qubit coupled through σx to a bath with α(t) = g² exp(-κ|t| - iΩt), g = 0.5, κ = Ω = 1
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    tol = 1e-13 # as in T16
    # Two different grids of the same length, so that the axis order of the result is pinned down. Neither contains
    # ω = 0, the pole of the steady-state mode (smallest |ω|: 0.21 and 0.058).
    ω_12 = collect(range(-4, 4, length=20))
    ω_2nd = collect(range(-3.1, 2.9, length=20)) # ω_23 of the three-point, ω_34 of the four-point function
    t_wait = 2.0 # waiting time t₂₃ of the four-point function, besides 0
    # Operators, as in the example a mix of left- and right-acting ones: o₁ = σx from the right, o₂ = σ⁻ from the left,
    # o₃ = σz from the right, o₄ = σx from the left. The right-acting ones are superoperators ρ ↦ ρo on the
    # column-major vectorised ρ; the left-acting ones are passed as plain operators (D5).
    o_1 = kron(transpose(σx), I(2))
    o_2 = σm
    o_3 = kron(transpose(σz), I(2))
    o_4 = σx

    # Reference: the pseudomode of T16, H = h_s ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    # Each transformed interval gives the resolvent G(ω) = -(𝓛 + iω)⁻¹ (convention ∫₀^∞ dt e^{+iωt}), a fixed one e^{𝓛t}:
    #     R(ω₁₂, ω₂₃) = Tr[O₃ G(ω₂₃) O₂ G(ω₁₂) O₁ v],   R(ω₁₂, t₂₃, ω₃₄) = Tr[O₄ G(ω₃₄) O₃ e^{𝓛t₂₃} O₂ G(ω₁₂) O₁ v]
    # (test_plan.md, section 3), with the joint superoperators O and v the joint steady or initial state. Rows are
    # indexed by the second frequency and columns by ω_12, as documented. N_b = 12, as in T18 and T19.
    N_b = 12
    D = 2N_b
    a = annihilation(N_b)
    H = kron(h_s, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    𝓛 = lindbladian(H, [sqrt(2κ) * kron(I(2), a)])
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    left(o) = kron(I(D), kron(o, I(N_b))) # system operator acting from the left on the vectorised joint state
    right(o) = kron(transpose(kron(o, I(N_b))), I(D)) # and from the right
    O_1, O_2, O_3, O_4 = right(σx), left(σm), right(σz), left(σx)
    trace = vec(Matrix(I, D, D))'
    v_ss = nullspace(𝓛)[:, 1] # joint steady state
    v_ss /= trace * v_ss
    v_0 = vec(kron(ρ0, ρ_vac)) # joint initial state of the transient forms
    LU_12 = [lu(𝓛 + im * w * I) for w in ω_12]
    LU_2nd = [lu(𝓛 + im * w * I) for w in ω_2nd]
    after_first(v) = [O_2 * -(LU_12[j] \ (O_1 * v)) for j in eachindex(ω_12)] # O₂ G(ω₁₂) O₁ v, for each ω₁₂
    # the second transformed interval, closed by the last operator and the trace
    second_interval(xs, O_last) = [-trace * O_last * (LU_2nd[i] \ xs[j]) for i in eachindex(ω_2nd), j in eachindex(ω_12)]
    E_wait = exp(𝓛 * t_wait)
    exact = Dict(
        "3-point stationary" => second_interval(after_first(v_ss), O_3),
        "3-point transient" => second_interval(after_first(v_0), O_3),
        "4-point stationary, t₂₃ = 0" => second_interval([O_3 * x for x in after_first(v_ss)], O_4),
        "4-point stationary, t₂₃ = 2" => second_interval([O_3 * (E_wait * x) for x in after_first(v_ss)], O_4),
        "4-point transient, t₂₃ = 2" => second_interval([O_3 * (E_wait * x) for x in after_first(v_0)], O_4))

    # uniTEMPO at Δt = 0.1 and 0.05; the generator log(q)/Δt differs from 𝓛 by the Trotter splitting, O(Δt²) (as in T19).
    # h_s is passed explicitly here; the default h_s = nothing is checked below (B33).
    Δts = (0.1, 0.05)
    errors = Dict(name => Float64[] for name in keys(exact)) # maximum error over both grids, for each Δt
    for Δt in Δts
        pt = uniTEMPO(σx, Δt, α, tol)
        n_wait = round(Int, t_wait / Δt)
        R = Dict(
            "3-point stationary" => three_point_correlations_fourier(pt, o_1, o_2, o_3, ω_12, ω_2nd; h_s=h_s),
            "3-point transient" => three_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, ω_12, ω_2nd; h_s=h_s),
            "4-point stationary, t₂₃ = 0" => four_point_correlations_fourier(pt, o_1, o_2, o_3, o_4, ω_12, 0, ω_2nd; h_s=h_s),
            "4-point stationary, t₂₃ = 2" => four_point_correlations_fourier(pt, o_1, o_2, o_3, o_4, ω_12, n_wait, ω_2nd; h_s=h_s),
            "4-point transient, t₂₃ = 2" => four_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, o_4, ω_12, n_wait, ω_2nd; h_s=h_s))
        for name in keys(exact)
            push!(errors[name], maximum(abs.(R[name] - exact[name])))
        end
        # Trotter error O(Δt²): observed 0.29 to 0.57·Δt², with max |R| ≈ 3.7. The transposed result is off by O(1),
        # so this also pins down the axis order (rows: ω_23 or ω_34, columns: ω_12).
        for name in keys(exact)
            @test errors[name][end] <= 1.0 * Δt^2
        end
        # plain operators are left-acting: the same result as their superoperators (transient form, as the stationary
        # one starts steadystate from a random Krylov vector)
        @test four_point_correlations_fourier(pt, ρ0, o_1, kron(I(2), σm), o_3, kron(I(2), σx), ω_12, n_wait, ω_2nd; h_s=h_s) ≈
              R["4-point transient, t₂₃ = 2"] atol = 1e-12
    end
    # halving Δt divides a Δt² error by 4: observed 3.984 to 4.008 (band as in T16)
    for name in keys(errors)
        @test 3.9 <= errors[name][1] / errors[name][2] <= 4.1
    end

    pt = uniTEMPO(σx, 0.1, α, tol)
    R_full = four_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, o_4, ω_12, 0, ω_2nd; h_s=zeros(2, 2))
    # B33 (fixed): the default h_s = nothing failed at `@assert size(h_s) == …` with a MethodError, in both functions
    # (the three-point one calls the four-point one). Now it is the same as no Hamiltonian; floating point only.
    @test four_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, o_4, ω_12, 0, ω_2nd) ≈ R_full atol = 1e-12
    @test size(three_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, ω_12, ω_2nd)) == (20, 20)
    # B34 (fixed): grids of different lengths were rejected, because the result was allocated with transposed axes.
    # A shorter grid gives the corresponding rows or columns of the full result; floating point only (observed 1e-13).
    @test four_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, o_4, ω_12, 0, ω_2nd[1:15]; h_s=zeros(2, 2)) ≈ R_full[1:15, :] atol = 1e-10
    @test four_point_correlations_fourier(pt, ρ0, o_1, o_2, o_3, o_4, ω_12[3:9], 0, ω_2nd; h_s=zeros(2, 2)) ≈ R_full[:, 3:9] atol = 1e-10
end
