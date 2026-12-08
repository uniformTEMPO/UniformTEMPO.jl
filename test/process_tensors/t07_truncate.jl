# T07 (test_plan.md): `UniformTEMPO.truncate`, and through it `orthogonalize` (canonical form of a uniform MPS).
# Runs on its own with `julia --project=. test/process_tensors/t07_truncate.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra
using Random
isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T07: truncate" begin
    Random.seed!(7)
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    d, Δt, n = 2, 0.1, 50
    # Qubit + damped pseudomode (the T02(b) model, with 0.2σz + 0.4σy inside the system-bath Hamiltonian):
    # H = h ⊗ 1 + g σx ⊗ (a + a†) + Ω 1 ⊗ a†a, L = √(2κ) 1 ⊗ a, mode in the vacuum.
    g, κ, Ω, N_b = 0.5, 1.0, 1.0, 6
    a = annihilation(N_b)
    H_sb = kron(0.2σz + 0.4σy, I(N_b)) + g * kron(σx, a + a') + Ω * kron(I(2), a' * a)
    L = sqrt(2κ) * kron(I(2), a)
    ρ_vac = zeros(ComplexF64, N_b, N_b)
    ρ_vac[1, 1] = 1
    pt = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_sb, [L], ρ_vac)
    D = bond_dim(pt)
    # the untruncated reference: dynamical maps (channel, validated in T05) and the process tensor on random
    # Liouville paths, which also probe the multi-time structure
    Φ_t = channel(pt, n)
    paths = [rand(1:d^2, 30) for _ in 1:20]

    # K7: truncate is not exported, so after `using UniformTEMPO` the unqualified name is Base.truncate
    @test truncate === Base.truncate

    # (a) The process tensor itself, with tol below every singular value (the smallest s_i/s_1 is about 1e-13):
    # only the change of gauge, which leaves the dynamics unchanged, with and without the preliminary SVD
    for pre_svd in (true, false)
        pt_a = UniformTEMPO.truncate(pt, 1e-14; pre_svd=pre_svd)
        @test bond_dim(pt_a) <= D
        @test pt_a.s_dim == d && pt_a.delta_t == Δt
        Φ_a = channel(pt_a, n)
        # atol 1e-10: canonical form iterated to 1e-14 and fixed points from an eigensolver (observed 2e-13)
        @test maximum(norm(Φ_a[k] - Φ_t[k]) for k in 1:n+1) <= 1e-10
        @test maximum(abs(pt_a(path) - pt(path)) for path in paths) <= 1e-10 # atol: as above
    end

    # (a′) Real cuts on the same process tensor: the bond dimension cannot grow as tol grows, and the error of the
    # dynamics shrinks as tol shrinks. tol bounds the discarded singular values, not this error, which scales
    # roughly as √tol (B13), so only the ordering is checked.
    bond_dims = Int[]
    deviations = Float64[]
    for tol in (1e-6, 1e-8, 1e-10, 1e-12)
        pt_cut = UniformTEMPO.truncate(pt, tol)
        Φ_cut = channel(pt_cut, n)
        push!(bond_dims, bond_dim(pt_cut))
        push!(deviations, maximum(norm(Φ_cut[k] - Φ_t[k]) for k in 1:n+1))
    end
    @test issorted([bond_dims; D])
    @test issorted(deviations; rev=true)
    @test deviations[1] > 1e-8 # the coarsest cut is well above rounding, so the ordering is a real check

    # (b) A redundant process tensor: q in both diagonal blocks of twice the bond dimension, with zero boundary
    # entries on the copy, which can therefore never be reached. Built from the bath part of the model alone, with
    # N_b = 3, and the default pre_svd = true: with 0.2σz + 0.4σy inside H, or with pre_svd = false, the canonical
    # form does not converge on the duplicated tensor and runs to its iteration limit with a warning, although
    # truncate still removes the copy (B14).
    N_b3 = 3
    a3 = annihilation(N_b3)
    H_3 = g * kron(σx, a3 + a3') + Ω * kron(I(2), a3' * a3)
    ρ_vac3 = zeros(ComplexF64, N_b3, N_b3)
    ρ_vac3[1, 1] = 1
    pt_3 = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H_3, [sqrt(2κ) * kron(I(2), a3)], ρ_vac3)
    D_3 = bond_dim(pt_3)
    Φ_3 = channel(pt_3, n)
    q_2 = zeros(ComplexF64, 2D_3, d^2, 2D_3, d^2)
    q_2[1:D_3, :, 1:D_3, :] = pt_3.q
    q_2[D_3+1:2D_3, :, D_3+1:2D_3, :] = pt_3.q
    pt_2 = UniformPTMPO(d, Δt, q_2, [pt_3.v_r; zeros(D_3)], transpose([pt_3.v_l[:]; zeros(D_3)]))
    @test bond_dim(pt_2) == 2D_3
    Φ_2 = channel(pt_2, n)
    @test maximum(norm(Φ_2[k] - Φ_3[k]) for k in 1:n+1) <= 1e-10 # atol: the same products plus exact zeros
    pt_b = UniformTEMPO.truncate(pt_2, 1e-14)
    @test bond_dim(pt_b) <= D_3
    Φ_b = channel(pt_b, n)
    @test maximum(norm(Φ_b[k] - Φ_3[k]) for k in 1:n+1) <= 1e-10 # atol: as in (a)
    @test maximum(abs(pt_b(path) - pt_3(path)) for path in paths) <= 1e-10

    # (c) A uniTEMPO process tensor (the T16 spin-boson model, Lorentzian bath α(t) = g² e^{−κ|t| − iΩt}),
    # truncated at growing tol: the bond dimension cannot grow, and the deviation from the untruncated
    # dynamics shrinks as tol shrinks.
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    pt_u = uniTEMPO(σx, Δt, α, 1e-12)
    h_s = 0.2σz + 0.4σy
    ρ_0 = ComplexF64[1 1; 1 1] / 2
    ρ_u = evolve(pt_u, ρ_0, 2n; h_s=h_s)
    bond_dims = Int[]
    deviations = Float64[]
    for tol in (1e-3, 1e-5, 1e-7, 1e-9)
        pt_c = UniformTEMPO.truncate(pt_u, tol)
        ρ_c = evolve(pt_c, ρ_0, 2n; h_s=h_s)
        push!(bond_dims, bond_dim(pt_c))
        push!(deviations, maximum(norm(ρ_c[k] - ρ_u[k]) for k in 1:2n+1))
    end
    @test issorted([bond_dims; bond_dim(pt_u)])
    @test issorted(deviations; rev=true)
    @test deviations[1] > 1e-8 # the coarsest cut is well above rounding, so the ordering is a real check
end
