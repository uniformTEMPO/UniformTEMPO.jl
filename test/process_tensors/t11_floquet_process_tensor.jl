# T11 (test_plan.md): `floquet_process_tensor`, and `steadystate` on a Floquet process tensor.
# Runs on its own with `julia --project=. test/process_tensors/t11_floquet_process_tensor.jl`, or through test/runtests.jl.
# OrdinaryDiffEq is not loaded here: it would switch the local_channel backend for the whole session (K2, D3),
# and this test checks the basic midpoint backend.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T11: floquet_process_tensor" begin
    Random.seed!(11) # random ρ_0; the Krylov solver starts from a random vector
    σx = [0 1; 1 0]
    σz = [1 0; 0 -1]
    d = 2
    # Qubit + damped pseudomode with the bath part only in the process tensor (as in T09(c)):
    # H_b = g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum. The process tensor is exact for any Δt.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    a = annihilation(N_b)
    H_b = g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    ρ_0 = random_density_matrix(d)

    # Drive of period T = 2 with m = 20 steps of Δt = 0.1 per period; h(t) does not commute with itself at other times
    T, m = 2.0, 20
    ω = 2π / T
    h(t) = σz + 0.5 * cos(ω * t) * σx
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(T / m, H_b, [L], ρ_vac)
    K = 10 # number of periods

    # (a) Commensurate period: one step of ptf is one period of evolve with h_s = h, sampled stroboscopically
    ptf = floquet_process_tensor(pt, h, T)
    @test ptf.delta_t == T
    @test ptf.s_dim == d
    @test bond_dim(ptf) == bond_dim(pt)
    @test ptf.v_r == pt.v_r && ptf.v_l == pt.v_l
    ρ_f = evolve(ptf, ρ_0, K)
    ρ_t = evolve(pt, ρ_0, K * m; h_s=h)
    # atol 1e-10: the same matrix products grouped differently, so they differ by floating-point rounding only
    @test maximum(norm(ρ_f[k+1] - ρ_t[k*m+1]) for k in 0:K) <= 1e-10
    @test norm(evolve(ptf, ρ_0, K; return_full=true) - evolve(pt, ρ_0, K * m; h_s=h, return_full=true)) <= 1e-10

    # (b) Non-commensurate period T′ = 2.03: floquet_process_tensor rescales pt with pt^y to the closest commensurate
    # step T′/m′, m′ = 20. Reference: the pseudomode process tensor built directly at that step, without ^.
    T′, m′ = 2.03, 20
    h′(t) = σz + 0.5 * cos(2π / T′ * t) * σx
    ptf′ = floquet_process_tensor(pt, h′, T′)
    @test ptf′.delta_t == T′
    pt′ = UniformTEMPO.UniformPTMPO_from_GKSL(T′ / m′, H_b, [L], ρ_vac)
    ρ_f′ = evolve(ptf′, ρ_0, K)
    ρ_t′ = evolve(pt′, ρ_0, K * m′; h_s=h′)
    # atol 1e-10: q^y goes through a Schur decomposition, accurate to about 1e-12 for this q (T06(b))
    @test maximum(norm(ρ_f′[k+1] - ρ_t′[k*m′+1]) for k in 0:K) <= 1e-10

    # (c) Floquet steady state from both solvers: a density matrix to which the dynamics returns after every period.
    # atol 1e-10: Krylov residual tolerance 1e-12 over the gap |1 − λ₂| ≈ 1.5 of the one-period map; ED is limited
    # by the eigenvector conditioning
    ρ_ss = steadystate(ptf)
    @test norm(ρ_ss - steadystate(ptf; ED=true)) <= 1e-10
    @test norm(ρ_ss - ρ_ss') <= 1e-10
    @test abs(tr(ρ_ss) - 1) <= 1e-12 # normalised by its own trace
    @test minimum(eigvals(Hermitian(ρ_ss))) >= -1e-10
    for use_ED in (false, true)
        x_ss = steadystate(ptf; return_full=true, ED=use_ED)
        @test size(x_ss) == (bond_dim(pt), d^2)
        # one period of evolve with h_s = h brings the full system-bath state back to itself
        @test norm(evolve(pt, x_ss, m; h_s=h, return_full=true) - x_ss) <= 1e-10
        ρ_period = evolve(pt, x_ss, 3m; h_s=h)
        @test maximum(norm(ρ_period[k*m+1] - ρ_ss) for k in 0:3) <= 1e-10
        # within a period the state does move, so the stroboscopic invariance above is not trivial
        @test maximum(norm(ρ - ρ_ss) for ρ in ρ_period) > 0.1
    end

    # (d) Independent reference: the exact one-period map P of the joint generator 𝓛(t), with h(t) ⊗ 1 + H_b as
    # Hamiltonian, as a product of exponentials at the midpoints of N_f fine steps (error O((T/N_f)²)).
    # 𝓛 is linear in the Hamiltonian: 𝓛(t) = 𝓛[σz ⊗ 1 + H_b, L] + cos(ωt) 𝓛[0.5σx ⊗ 1, no jumps].
    D = d * N_b
    𝓛_0 = lindbladian(kron(σz, I(N_b)) + H_b, [L])
    𝓛_x = lindbladian(0.5 * kron(σx, I(N_b)), Matrix{ComplexF64}[])
    P = Matrix{ComplexF64}[]
    for N_f in (640, 1280)
        δ = T / N_f
        P_N = Matrix{ComplexF64}(I, D^2, D^2)
        for j in 1:N_f
            P_N = exp((𝓛_0 + cos(ω * (j - 0.5) * δ) * 𝓛_x) * δ) * P_N
        end
        push!(P, P_N)
    end
    # the reference has converged: doubling N_f changes it by far less than the Trotter errors compared below (≥ 3e-5)
    @test opnorm(P[1] - P[2]) <= 1e-5
    P_exact = P[2]
    # exact stroboscopic states ρ(kT) and the exact Floquet steady state, the fixed point of P (asserted unique)
    x = vec(kron(ρ_0, ρ_vac))
    ρ_exact = [ptrace_bath(reshape(x, D, D), d, N_b)]
    for k in 1:K
        x = P_exact * x
        push!(ρ_exact, ptrace_bath(reshape(x, D, D), d, N_b))
    end
    F = eigen(P_exact)
    @test count(abs.(F.values .- 1) .< 1e-6) == 1
    ρ_ss_SB = reshape(F.vectors[:, argmin(abs.(F.values .- 1))], D, D)
    ρ_ss_exact = ptrace_bath(ρ_ss_SB / tr(ρ_ss_SB), d, N_b)
    # Floquet process tensors at Δt = 0.1, 0.05, 0.025: the half-step splitting around the process tensor has a
    # global error O(Δt²), so each halving of Δt divides the error by 4. Both half steps on one side of the process
    # tensor would give 2 (probed: 1.97).
    errors, errors_ss = Float64[], Float64[]
    for m_Δt in (20, 40, 80)
        ptf_Δt = floquet_process_tensor(UniformTEMPO.UniformPTMPO_from_GKSL(T / m_Δt, H_b, [L], ρ_vac), h, T)
        ρ_Δt = evolve(ptf_Δt, ρ_0, K)
        push!(errors, maximum(norm(ρ_Δt[k+1] - ρ_exact[k+1]) for k in 0:K))
        push!(errors_ss, norm(steadystate(ptf_Δt) - ρ_ss_exact))
    end
    # two ratios each, which rule out a constant offset
    @test 3 <= errors[1] / errors[2] <= 5
    @test 3 <= errors[2] / errors[3] <= 5
    @test 3 <= errors_ss[1] / errors_ss[2] <= 5
    @test 3 <= errors_ss[2] / errors_ss[3] <= 5

    # (e) Inputs. A period shorter than Δt/2 gives one step per period (pt^0.4 here), compared with the pseudomode
    # process tensor built directly at that step; atol as in (b).
    T″ = 0.04
    h″(t) = σz + 0.5 * cos(2π / T″ * t) * σx
    ptf″ = floquet_process_tensor(pt, h″, T″)
    @test ptf″.delta_t == T″
    pt″ = UniformTEMPO.UniformPTMPO_from_GKSL(T″, H_b, [L], ρ_vac)
    @test maximum(norm(ρ_f″ - ρ_t″) for (ρ_f″, ρ_t″) in zip(evolve(ptf″, ρ_0, K), evolve(pt″, ρ_0, K; h_s=h″))) <= 1e-10
    # rejected inputs (B17)
    @test_throws "Period T should be positive." floquet_process_tensor(pt, h, -T)
    @test_throws "Period T should be positive." floquet_process_tensor(pt, h, 0.0)
    @test_throws "Function h_s must return a matrix." floquet_process_tensor(pt, t -> 1.0, T)
    @test_throws "System Hamiltonian has inconsistent dimensions." floquet_process_tensor(pt, t -> zeros(3, 3), T)
end
