# T25 (test_plan.md): `two_point_correlations_fourier_schur` (not exported) against the diagonalisation version
# `two_point_correlations_fourier` and against the exact resolvent of the pseudomode (the model of T19).
# Runs on its own with `julia --project=. test/process_tensors/t25_fourier_schur.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T25: two_point_correlations_fourier_schur" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    # the model of T19: qubit coupled through σx to a bath with α(t) = g² exp(-κ|t| - iΩt), g = 0.5, κ = Ω = 1
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    Δt = 0.1
    # 50 frequencies in [-5, 5], both signs (the Schur variant had the opposite sign until the D5 fix, B32); 0 is not
    # on the grid
    ω = collect(range(-5, 5, length=50))
    # The function takes the matrix log of the transfer matrix, of size χ·s_dim²; Julia's log returns wrong results at
    # random above 64 × 64 (B28, LinearAlgebra.jl #1803), so both tensors below stay at or below 64.

    # Exact resolvent of the pseudomode with N_b Fock states (test_plan.md, section 3, as in T19):
    # C(ω) = -Tr[(σz ⊗ 1) (𝓛 + iω)⁻¹ (σx ⊗ 1) v] for the joint initial state v, ∫₀^∞ dt e^{+iωt} convention.
    # (the helpers below assign no name of the testset, so they cannot rebind its variables)
    function pseudomode(N_b)
        b = annihilation(N_b)
        return kron(h_s, I(N_b)) + g * kron(σx, b + b') + Ω * kron(I(2), b' * b), sqrt(2κ) * kron(I(2), b)
    end
    function C_exact(H, L, N_b, ρ_s)
        D = 2N_b
        𝓛 = lindbladian(H, [L])
        left(o) = kron(I(D), kron(o, I(N_b)))
        trace = vec(Matrix(I, D, D))'
        if ρ_s === nothing # joint steady state
            v = nullspace(𝓛)[:, 1]
            v /= trace * v
        else # ρ_s ⊗ |0⟩⟨0|
            vacuum = zeros(ComplexF64, N_b, N_b)
            vacuum[1, 1] = 1
            v = vec(kron(ρ_s, vacuum))
        end
        return [-(trace * left(σz) * ((𝓛 + im * w * I) \ (left(σx) * v))) for w in ω]
    end

    # (a) The exact process tensor of a pseudomode with N_b = 3 (χ = 9, χ·s_dim² = 36). Its transfer matrix is
    # exp(𝓛Δt), so the generator log(q)/Δt is 𝓛 itself and the result is exact up to rounding: rtol 1e-10 (observed
    # 7e-13, from the matrix log and the triangular solves). Initial states: the full steady state from
    # steadystate(...; return_full=true), as the function has no stationary form, and a system state.
    N_b = 3
    H, L = pseudomode(N_b)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H, [L], ρ_vac) # h_s is part of H
    x_ss = steadystate(pt; return_full=true)
    c_ss = UniformTEMPO.two_point_correlations_fourier_schur(pt, x_ss, σx, σz, ω)
    c_0 = UniformTEMPO.two_point_correlations_fourier_schur(pt, ρ0, σx, σz, ω)
    @test c_ss ≈ C_exact(H, L, N_b, nothing) rtol = 1e-10
    @test c_0 ≈ C_exact(H, L, N_b, ρ0) rtol = 1e-10
    # the same as the diagonalisation version; floating point (observed 1e-12)
    @test c_ss ≈ two_point_correlations_fourier(pt, x_ss, σx, σz, ω) rtol = 1e-10
    @test c_0 ≈ two_point_correlations_fourier(pt, ρ0, σx, σz, ω) rtol = 1e-10

    # (b) uniTEMPO for the T19 model at tol = 1e-8, with h_s passed (χ = 15, χ·s_dim² = 60). Against the diagonalisation
    # version: floating point, both work on the same transfer matrix (observed 2e-12, max |C| ≈ 2.5).
    pt = uniTEMPO(σx, Δt, α, 1e-8)
    @test 4 * bond_dim(pt) <= 64
    x_ss = steadystate(pt; h_s=h_s, return_full=true)
    c_ss = UniformTEMPO.two_point_correlations_fourier_schur(pt, x_ss, σx, σz, ω; h_s=h_s)
    c_0 = UniformTEMPO.two_point_correlations_fourier_schur(pt, ρ0, σx, σz, ω; h_s=h_s)
    @test c_ss ≈ two_point_correlations_fourier(pt, x_ss, σx, σz, ω; h_s=h_s) rtol = 1e-10
    @test c_0 ≈ two_point_correlations_fourier(pt, ρ0, σx, σz, ω; h_s=h_s) rtol = 1e-10
    # Against the exact resolvent (N_b = 12, as in T19): the Trotter error of T19, bound 0.4·Δt² (observed 0.204·Δt²
    # and 0.135·Δt²). Only Δt = 0.1: at Δt = 0.05 and tol = 1e-8 the compression error dominates (K19), and a tighter
    # tol would take χ·s_dim² above 64 (B28).
    H, L = pseudomode(12)
    @test maximum(abs.(c_ss - C_exact(H, L, 12, nothing))) <= 0.4 * Δt^2
    @test maximum(abs.(c_0 - C_exact(H, L, 12, ρ0))) <= 0.4 * Δt^2
end
