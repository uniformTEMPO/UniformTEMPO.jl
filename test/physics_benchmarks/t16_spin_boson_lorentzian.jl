# T16 (test_plan.md): spin-boson model with a Lorentzian bath, `uniTEMPO` + `evolve` with a system Hamiltonian that
# does not commute with the coupling, against the exact pseudomode solution (mirrors examples/spin_boson.jl).
# Runs on its own with `julia --project=. test/physics_benchmarks/t16_spin_boson_lorentzian.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T16: Spin-boson model with a Lorentzian bath against the exact pseudomode solution" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    # qubit coupled through σx to a bath with α(t) = g² exp(-κ|t| - iΩt), g = 0.5, κ = Ω = 1 (the bath of T01)
    g, κ, Ω = 0.5, 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    t_max = 10
    # tol = 1e-13: the compression error is then below the Richardson residual of (c); at 1e-12 it sets that residual
    # (7.7e-6 instead of 9.7e-7), at 1e-10 it already spoils the Δt² scaling at Δt = 0.05 (K19).
    tol = 1e-13
    bloch(ρ) = real.([tr(σx * ρ), tr(σy * ρ), tr(σz * ρ)])

    # Reference: one damped bosonic mode in the vacuum reproduces this bath exactly, since ⟨(a + a†)(t)(a + a†)(0)⟩ =
    # exp(-κt - iΩt) for L = √(2κ) a (pseudomode: Garraway, Phys. Rev. A 55, 2290 (1997), doi:10.1103/PhysRevA.55.2290;
    # Tamascelli et al., Phys. Rev. Lett. 120, 030402 (2018), doi:10.1103/PhysRevLett.120.030402):
    #     H = h_s ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a,   L = √(2κ) 1 ⊗ a.
    # N_b = 12 Fock states: the Bloch vector differs from N_b = 16 by 1.4e-14 for t ≤ 10.
    N_b = 12
    a = annihilation(N_b)
    H = kron(h_s, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    𝓛 = lindbladian(H, [sqrt(2κ) * kron(I(2), a)])
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    # exact Bloch vectors on the grid t = 0.05k of the finer step
    δ = 0.05
    P = exp(𝓛 * δ)
    v = vec(kron(ρ0, ρ_vac))
    r_exact = Vector{Float64}[]
    for k in 0:round(Int, t_max / δ)
        push!(r_exact, bloch(ptrace_bath(reshape(v, 2N_b, 2N_b), 2, N_b)))
        v = P * v
    end

    # uniTEMPO + evolve at Δt = 0.1 and Δt/2 = 0.05. The influence functional is exact up to tol; what remains is the
    # splitting of h_s and the bath within each step, a Trotter error of second order.
    Δts = (0.1, 0.05)
    r = Vector{Vector{Float64}}[] # Bloch vectors for each Δt, at t = nΔt
    errors = Float64[] # maximum Bloch-vector error over t ≤ 10, for each Δt
    for Δt in Δts
        N = round(Int, t_max / Δt)
        stride = round(Int, Δt / δ)
        pt = uniTEMPO(σx, Δt, α, tol)
        ρ = evolve(pt, ρ0, N; h_s=h_s) # ρ[n + 1] is the state at t = nΔt
        push!(r, bloch.(ρ))
        push!(errors, maximum(norm(r[end][n+1] - r_exact[stride*n+1]) for n in 0:N))
        # (a) Trotter error O(Δt²): observed 0.0614·Δt² at both steps
        @test errors[end] <= 0.1 * Δt^2
        # (d) the trace drifts linearly in n (K20, issue #9): observed 91·tol per step at Δt = 0.1 and 130·tol at
        # Δt = 0.05. Bound 1e3·n·tol.
        @test all(abs(tr(ρ[n+1]) - 1) <= 1e3 * n * tol for n in 1:N)
        # (e) positivity: no negative eigenvalue observed; -1e-10 allows for rounding. Hermitian(ρ) reads the upper
        # triangle, which is enough as ρ is Hermitian to ~1e-8 (K20).
        @test minimum(minimum(eigvals(Hermitian(x))) for x in ρ) >= -1e-10
    end
    # (b) halving Δt divides a Δt² error by 4: observed 4.001. At tol = 1e-10 the compression error at Δt = 0.05
    # gives 2.8 (K19), outside this band.
    @test 3.9 <= errors[1] / errors[2] <= 4.1
    # (c) Richardson extrapolation (4 r(Δt/2) - r(Δt))/3 removes the Δt² term, on the common grid t = 0.1n.
    # The remainder (observed 9.7e-7, 1/160 of the Δt = 0.05 error) comes from higher orders in Δt and the
    # compression; bound a tenth of the Δt = 0.05 error.
    residual = maximum(norm((4 * r[2][2n+1] - r[1][n+1]) / 3 - r_exact[2n+1]) for n in 0:round(Int, t_max / Δts[1]))
    @test residual <= errors[2] / 10
end
