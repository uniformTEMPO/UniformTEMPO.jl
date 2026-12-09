# T24 (test_plan.md): the two other ways of combining two environments, `UniformTEMPO.triangular_combine` (ACE
# combination with preselection of the singular values) and `UniformTEMPO.combine_no_trotter` (re-exponentiation of
# the summed generators), on the two-bath model of T21, against `+` and the exact two-pseudomode dynamics.
# Runs on its own with `julia --project=. test/physics_benchmarks/t24_combine_variants.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T24: triangular_combine and combine_no_trotter" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    # the model of T21: baths α(t) = g² exp(-κ|t| - iΩt), g² = 0.2, κ = Ω = 1, coupled through σx and σz
    g, κ, Ω = sqrt(0.2), 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    t_max = 10
    bloch(ρ) = real.([tr(σx * ρ), tr(σy * ρ), tr(σz * ρ)])
    "largest distance between two lists of Bloch vectors"
    max_diff(r1, r2) = maximum(norm(r1[k] - r2[k]) for k in eachindex(r1))

    """
        two_mode_bloch(N_b, δ)

    Exact Bloch vectors at the times 0, δ, …, t_max of the qubit coupled to one damped mode per bath (pseudomodes in
    the vacuum, N_b Fock states each), as in T21.
    """
    function two_mode_bloch(N_b, δ)
        a = annihilation(N_b)
        a₁ = kron(a, I(N_b))
        a₂ = kron(I(N_b), a)
        H = kron(h_s, I(N_b^2)) + g * kron(σx, a₁ + a₁') + g * kron(σz, a₂ + a₂') + Ω * kron(I(2), a₁' * a₁ + a₂' * a₂)
        L_ops = [sqrt(2κ) * kron(I(2), a₁), sqrt(2κ) * kron(I(2), a₂)]
        ρ_vac = zeros(ComplexF64, N_b^2, N_b^2)
        ρ_vac[1, 1] = 1
        return [bloch(ptrace_bath(ρ, 2, N_b^2)) for ρ in gksl_propagate(H, L_ops, kron(ρ0, ρ_vac), t_max, δ)]
    end
    r_exact = two_mode_bloch(10, 0.05) # N_b = 10: converged to 1.6e-10 in the Fock cutoff (T21)

    # (a) triangular_combine on the uniTEMPO tensors of the two baths, tol = 1e-12 (bond dimensions 26 and 21 at
    # Δt = 0.1 and 0.05; 676 and 441 combined). `+` splits the tensor with the smaller bond dimension (the first one on
    # a tie) in half steps around the other; triangular_combine(pt_a, pt_b, tol) splits pt_b. The calls below use the
    # same splitting.
    tol = 1e-12
    for Δt in (0.1, 0.05)
        N = round(Int, t_max / Δt)
        r_ref = r_exact[1:round(Int, Δt / 0.05):end]
        pt1 = uniTEMPO(σx, Δt, α, tol)
        pt2 = uniTEMPO(σz, Δt, α, tol)
        pt = pt1 + pt2
        r_plus = bloch.(evolve(pt, ρ0, N; h_s=h_s))
        outer, inner = bond_dim(pt1) <= bond_dim(pt2) ? (pt1, pt2) : (pt2, pt1)
        # cut 0 keeps every pair of singular values: the contraction of `+` in the canonical gauge of both tensors;
        # rounding only (observed 7e-12 and 4e-10)
        pt_all = UniformTEMPO.triangular_combine(inner, outer, 0)
        @test bond_dim(pt_all) == bond_dim(pt)
        @test max_diff(bloch.(evolve(pt_all, ρ0, N; h_s=h_s)), r_plus) <= 1e-8
        # Finite cuts: the pairs s1_i s2_j ≤ cut·s1_1 s2_1 are dropped. As for truncate (B13), the dynamics change by
        # far more than the cut: observed 6.6–230·√cut.
        changes = Float64[]
        r_tri = r_plus
        for cut in (1e-8, 1e-10, 1e-12)
            pt_tri = UniformTEMPO.triangular_combine(inner, outer, cut)
            r_tri = bloch.(evolve(pt_tri, ρ0, N; h_s=h_s))
            push!(changes, max_diff(r_tri, r_plus))
            @test bond_dim(pt_tri) < bond_dim(pt)
            @test changes[end] <= 1000 * sqrt(cut)
        end
        @test issorted(changes; rev=true)
        # at cut 1e-12 the error against the exact dynamics is the Trotter error of `+` (observed 0.0626·Δt², T21)
        @test max_diff(r_tri, r_ref) <= 0.1 * Δt^2
    end
    # Against truncate(pt1 + pt2, cut), on the docs example (tol = 1e-8, Δt = 0.05, bond dimension 100; at the bond
    # dimension 676 above, truncate takes hours, B27): the preselection drops about as much as the truncation,
    # observed 1.14 and 1.78 times the change caused by truncate at the cuts 1e-6 and 1e-8.
    pt1 = uniTEMPO(σx, 0.05, α, 1e-8)
    pt2 = uniTEMPO(σz, 0.05, α, 1e-8)
    pt = pt1 + pt2
    r_plus = bloch.(evolve(pt, ρ0, 200; h_s=h_s))
    outer, inner = bond_dim(pt1) <= bond_dim(pt2) ? (pt1, pt2) : (pt2, pt1)
    for cut in (1e-6, 1e-8)
        change_tri = max_diff(bloch.(evolve(UniformTEMPO.triangular_combine(inner, outer, cut), ρ0, 200; h_s=h_s)), r_plus)
        change_trunc = max_diff(bloch.(evolve(UniformTEMPO.truncate(pt, cut), ρ0, 200; h_s=h_s)), r_plus)
        @test change_tri <= 3 * change_trunc
    end

    # (b) combine_no_trotter builds exp(log Q₁ ⊗ 1 + 1 ⊗ log Q₂), with Q₁ and Q₂ the tensors as matrices on (aux, sys).
    # On pseudomode tensors Q_i = exp(Δt 𝓛_i), so the result is exp(Δt(𝓛₁ + 𝓛₂)): the exact joint propagator, with no
    # Trotter error at any Δt. Checked against the two-mode model at the same N_b (so the Fock cutoff does not enter),
    # with h_s inside the first tensor. Broken until B25 (written for another index order of q) is fixed: observed
    # 5e-14 and 1.4e-13 with the corrected function; bound 1e-12, the rounding of log and exp on 324 × 324 matrices.
    # (names differ from those inside two_mode_bloch, which would otherwise assign them)
    N_b = 3
    b = annihilation(N_b)
    ρ_b = zeros(ComplexF64, N_b, N_b)
    ρ_b[1, 1] = 1
    H1 = kron(h_s, I(N_b)) + g * kron(σx, b + b') + Ω * kron(I(2), b' * b)
    H2 = g * kron(σz, b + b') + Ω * kron(I(2), b' * b)
    L = sqrt(2κ) * kron(I(2), b)
    for Δt in (0.2, 0.1)
        N = round(Int, t_max / Δt)
        pg1 = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H1, [L], ρ_b)
        pg2 = UniformTEMPO.UniformPTMPO_from_GKSL(Δt, H2, [L], ρ_b)
        r_ref = two_mode_bloch(N_b, Δt)
        @test_broken max_diff(bloch.(evolve(UniformTEMPO.combine_no_trotter(pg1, pg2), ρ0, N)), r_ref) <= 1e-12
        # `+` of the same tensors carries the Trotter error between the two modes (observed 0.031·Δt²)
        @test max_diff(bloch.(evolve(pg1 + pg2, ρ0, N)), r_ref) >= 0.01 * Δt^2
    end
    # On uniTEMPO tensors (tol = 1e-8, Δt = 0.1, χ = 14) with h_s in evolve, the error is the splitting of h_s, as for
    # `+` (observed 0.063·Δt² with the corrected function). The logarithms here are 56 × 56: Julia's matrix log
    # returns wrong results at random for matrices larger than 64 × 64 (B28, Julia 1.11.7), so larger tensors are
    # avoided.
    Δt = 0.1
    pt1 = uniTEMPO(σx, Δt, α, 1e-8)
    pt2 = uniTEMPO(σz, Δt, α, 1e-8)
    @test_broken max_diff(bloch.(evolve(UniformTEMPO.combine_no_trotter(pt1, pt2), ρ0, round(Int, t_max / Δt); h_s=h_s)), r_exact[1:2:end]) <= 0.1 * Δt^2

    # (c) Time steps. A step changed with ^ differs by rounding (0.1·3 = 0.30000000000000004). All three functions
    # compare steps with ≈ (B26: triangular_combine and combine_no_trotter used ==, K18) and accept it;
    # combine_no_trotter is broken here because of B25 (DimensionMismatch). Different steps are rejected.
    pa = uniTEMPO(σx, 0.3, α, 1e-8)
    pb = uniTEMPO(σz, 0.1, α, 1e-8)^3
    @test pa.delta_t != pb.delta_t && pa.delta_t ≈ pb.delta_t
    @test (pa + pb).delta_t ≈ 0.3
    @test UniformTEMPO.triangular_combine(pa, pb, 1e-8).delta_t ≈ 0.3
    @test_broken UniformTEMPO.combine_no_trotter(pa, pb) isa UniformPTMPO
    pc = uniTEMPO(σz, 0.2, α, 1e-8)
    @test_throws "time steps should be equal" UniformTEMPO.triangular_combine(pa, pc, 1e-8)
    @test_throws "time steps should be equal" UniformTEMPO.combine_no_trotter(pa, pc)
end
