# T06 (test_plan.md): process tensor algebra, the power pt^y and the products pt * Φ and Φ * pt with a channel Φ.
# Runs on its own with `julia --project=. test/process_tensors/t06_algebra.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T06: Process tensor algebra ^ and *" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    d, Δt, n = 2, 0.1, 50
    # Qubit + damped pseudomode (the T02(b) model, with 0.2σz + 0.4σy inside the system-bath Hamiltonian):
    # H = h ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    # q is e^{𝓛Δt} with rows and columns permuted alike, so pt^y is the same model with time step yΔt.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    a = annihilation(N_b)
    H_sb = kron(0.2σz + 0.4σy, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)
    𝓛 = lindbladian(H_sb, [L])

    # (a) pt^2: one step of pt^2 is two steps of pt (channel validated in T05)
    pt_2 = pt^2
    @test pt_2.delta_t == 2Δt
    @test bond_dim(pt_2) == bond_dim(pt)
    @test pt_2.v_r == pt.v_r && pt_2.v_l == pt.v_l
    Φ_t = channel(pt, 2n)
    Φ_2_t = channel(pt_2, n)
    # atol 1e-10: q² against repeated products of q, floating-point rounding only
    @test maximum(norm(Φ_2_t[k+1] - Φ_t[2k+1]) for k in 0:n) <= 1e-10

    # (b) pt^0.5: the principal square root of q. Squared, it gives back q; evolved, it gives the exact reduced map
    # ρ ↦ Tr_B[exp(𝓛kΔt/2)(ρ ⊗ |0⟩⟨0|)] at every half step.
    pt_half = pt^0.5
    @test pt_half.delta_t == Δt / 2
    @test (pt_half^2).delta_t == Δt
    # atol 1e-10: Schur-based square root of the 144 × 144 matrix q, then squared (observed 1e-13)
    @test norm((pt_half^2).q - pt.q) <= 1e-10
    Φ_half_t = channel(pt_half, 2n)
    P_t = [exp(𝓛 * k * Δt / 2) for k in 0:2n]
    Φ_exact = [superoperator(ρ -> ptrace_bath(reshape(P * vec(kron(ρ, ρ_vac)), d * N_b, d * N_b), d, N_b), d) for P in P_t]
    @test maximum(norm(Φ_half_t[k] - Φ_exact[k]) for k in 1:2n+1) <= 1e-10 # atol: as above (observed 7e-13)

    # Two non-commuting unitary channels, Φ = superoperator of ρ ↦ UρU† acting on vec(ρ)
    U_1 = exp(-0.3im * σx)
    U_2 = exp(-0.5im * σz)
    Φ_1 = superoperator(ρ -> U_1 * ρ * U_1', d)
    Φ_2 = superoperator(ρ -> U_2 * ρ * U_2', d)
    @test norm(Φ_1 * Φ_2 - Φ_2 * Φ_1) > 0.1 # the two orders differ, so the checks below fix which side acts first

    # (c) Trivial process tensor: each step of Φ_1 * pt * Φ_2 applies Φ_2 first, then Φ_1
    Φ_t = channel(Φ_1 * UniformPTMPO(d, Δt) * Φ_2, n)
    # atol 1e-10: products of exact unitary channels, floating-point rounding only
    @test maximum(norm(Φ_t[k+1] - (Φ_1 * Φ_2)^k) for k in 0:n) <= 1e-10

    # (d) Pseudomode process tensor: the channels act on the system leg only. Exact joint step
    # X ↦ V_1 [exp(𝓛Δt)(V_2 X V_2†)] V_1† with V = U ⊗ 1 on system ⊗ bath, then traced over the bath.
    V_1 = kron(U_1, I(N_b))
    V_2 = kron(U_2, I(N_b))
    S = superoperator(X -> V_1 * X * V_1', d * N_b) * exp(𝓛 * Δt) * superoperator(X -> V_2 * X * V_2', d * N_b)
    Φ_t = channel(Φ_1 * pt * Φ_2, n)
    S_t = [S^k for k in 0:n]
    Φ_exact = [superoperator(ρ -> ptrace_bath(reshape(S_k * vec(kron(ρ, ρ_vac)), d * N_b, d * N_b), d, N_b), d) for S_k in S_t]
    @test maximum(norm(Φ_t[k] - Φ_exact[k]) for k in 1:n+1) <= 1e-10 # atol: as in (c)

    # (e) The identity channel changes nothing, on either side
    Id = Matrix{ComplexF64}(I, d^2, d^2)
    @test norm((pt * Id).q - pt.q) <= 1e-10 # atol: as in (c)
    @test norm((Id * pt).q - pt.q) <= 1e-10
    @test (Id * pt).delta_t == pt.delta_t && (Id * pt).v_r == pt.v_r && (Id * pt).v_l == pt.v_l

    # Rejected inputs: a channel of the wrong size, and a power y ≤ 0, which would give a time step ≤ 0 (B10)
    @test_throws "Channel shape inconsistent." pt * zeros(3, 3)
    @test_throws "Channel shape inconsistent." zeros(9, 9) * pt
    # y as a variable: Julia rewrites a literal pt^-1 as inv(pt), which never reaches ^
    for y in (0, -1)
        @test_throws "Power y should be positive." pt^y
    end
end
