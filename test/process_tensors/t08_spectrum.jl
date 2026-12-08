# T08 (test_plan.md): `spectrum`, the eigen-decomposition of the transfer matrix, including `enforce_physical`.
# Runs on its own with `julia --project=. test/process_tensors/t08_spectrum.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T08: spectrum" begin
    Random.seed!(8)
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    Δt = 0.1
    # Multisets of complex numbers are compared by nearest match in both directions: sorting could swap the members
    # of a complex-conjugate pair, which share a real part, through rounding.

    # (a) Trivial process tensor and a random Hermitian h_s (d = 3): the transfer matrix is the unitary superoperator
    # of e^{−i h_s Δt}, whose rates are γ = −i(E_i − E_j) for all pairs i, j.
    d = 3
    h_s = random_hermitian(d)
    E = eigvals(Hermitian(h_s))
    γ_exact = vec([-im * (E[i] - E[j]) for i in 1:d, j in 1:d])
    @test (maximum(E) - minimum(E)) * Δt < π # no frequency is folded by the principal logarithm
    pt = UniformPTMPO(d, Δt)
    γ, R = spectrum(pt; h_s=h_s)
    @test length(γ) == d^2 && size(R) == (d^2, d^2)
    # atol 1e-12: eigenvalues of a unitary, hence normal, matrix are well conditioned (observed 3e-14)
    @test maximum(minimum(abs.(γ .- g)) for g in γ_exact) <= 1e-12
    @test maximum(minimum(abs.(γ_exact .- g)) for g in γ) <= 1e-12
    @test maximum(abs.(real.(γ))) <= 1e-12
    q = reshape(include_system_hamiltonian(pt, h_s).q, d^2, d^2)
    @test norm(R * Diagonal(exp.(γ * Δt)) * inv(R) - q) <= 1e-12

    # (b) Qubit + damped pseudomode (the T02(b) model, with 0.2σz + 0.4σy inside the system-bath Hamiltonian):
    # q is e^{𝓛Δt} with rows and columns permuted alike, so γ are the eigenvalues of 𝓛.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    a = annihilation(N_b)
    H_sb = kron(0.2σz + 0.4σy, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)
    λ_exact = eigvals(lindbladian(H_sb, [L]))
    @test maximum(abs.(imag.(λ_exact))) * Δt < π # no frequency is folded by the principal logarithm
    γ, R = spectrum(pt)
    # atol 1e-10: eigenvalues of the non-normal 144 × 144 matrix q, limited by the conditioning of R, about 3e3 (observed 5e-13)
    @test maximum(minimum(abs.(γ .- λ)) for λ in λ_exact) <= 1e-10
    @test maximum(minimum(abs.(λ_exact .- g)) for g in γ) <= 1e-10
    @test abs(γ[1]) <= 1e-10 # unique steady state: the slowest mode is stationary
    @test maximum(real.(γ)) <= 1e-10
    q = reshape(pt.q, size(R)...)
    for n_t in (1, 10)
        # atol 1e-10: as above, now through inv(R) (observed 4e-12)
        @test norm(R * Diagonal(exp.(γ * n_t * Δt)) * inv(R) - q^n_t) <= 1e-10
    end

    # (c) enforce_physical: γ[1] is set to zero, every other γ with positive real part keeps only its imaginary part,
    # and R is unchanged. On (b) only γ[1] changes; a tensor scaled by 1.1 shifts every Re γ up by log(1.1)/Δt ≈ 0.95,
    # so that several modes grow and the clipping is exercised.
    γ_p, R_p = spectrum(pt; enforce_physical=true)
    @test γ_p[1] == 0
    @test γ_p[2:end] == γ[2:end]
    @test R_p == R
    pt_growing = UniformPTMPO(pt.s_dim, Δt, 1.1 * pt.q, pt.v_r, pt.v_l)
    γ_g, R_g = spectrum(pt_growing)
    @test count(real.(γ_g) .> 0) > 1
    γ_gp, R_gp = spectrum(pt_growing; enforce_physical=true)
    @test γ_gp[1] == 0
    @test all(real.(γ_gp) .<= 0)
    @test all(γ_gp[k] == (real(γ_g[k]) > 0 ? im * imag(γ_g[k]) : γ_g[k]) for k in 2:length(γ_g))
    @test R_gp == R_g
end
