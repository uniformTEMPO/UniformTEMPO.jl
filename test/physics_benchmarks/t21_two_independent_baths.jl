# T21 (test_plan.md): a qubit coupled to two independent baths through σx and σz (the example of docs/src/advanced.md,
# "Combining two environments"), through `+` of two `uniTEMPO` tensors and through multi-operator `uniTEMPO` with
# non-commuting operators, against the exact model with two pseudomodes; `truncate` of the combined tensor; and the
# time steps accepted by `+`.
# Runs on its own with `julia --project=. test/physics_benchmarks/t21_two_independent_baths.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using LinearAlgebra

isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))

@testset "T21: Two independent baths" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    # both baths α(t) = g² exp(-κ|t| - iΩt) with g² = 0.2, κ = Ω = 1, as in the docs
    g, κ, Ω = sqrt(0.2), 1.0, 1.0
    α(t) = g^2 * exp(-κ * abs(t) - im * Ω * t)
    h_s = 0.2σz + 0.4σy
    ρ0 = [0.5 0.5; 0.5 0.5] # |+⟩⟨+|
    t_max = 10
    # tol = 1e-12: the Δt ratios of (a) and (b) are 3.877 and 3.762 at tol = 1e-10, 4.004 and 4.006 at 1e-12
    tol = 1e-12
    bloch(ρ) = real.([tr(σx * ρ), tr(σy * ρ), tr(σz * ρ)])

    # Reference: one damped mode per bath, in the vacuum (pseudomodes, as in T16), coupled through σx and σz:
    #     H = h_s ⊗ 1 + g σx ⊗ (a₁ + a₁†) + g σz ⊗ (a₂ + a₂†) + Ω (a₁†a₁ + a₂†a₂),   L_i = √(2κ) a_i,
    # propagated in matrix form with gksl_propagate (exact_references.jl; equal to exp(δ𝓛) of `lindbladian` to 2e-14
    # at N_b = 4). N_b = 10 Fock states per mode: the Bloch vector changes by 1.6e-10 from N_b = 9 (by 1.2e-3 from
    # N_b = 4 to 5, so the N_b = 4 of the plan is not enough).
    N_b = 10
    a = annihilation(N_b)
    a₁ = kron(a, I(N_b))
    a₂ = kron(I(N_b), a)
    H = kron(h_s, I(N_b^2)) + g * kron(σx, a₁ + a₁') + g * kron(σz, a₂ + a₂') + Ω * kron(I(2), a₁' * a₁ + a₂' * a₂)
    L_ops = [sqrt(2κ) * kron(I(2), a₁), sqrt(2κ) * kron(I(2), a₂)]
    ρ_vac = zeros(ComplexF64, N_b^2, N_b^2)
    ρ_vac[1, 1] = 1
    δ = 0.05 # exact Bloch vectors on the grid t = 0.05k
    r_exact = [bloch(ptrace_bath(ρ, 2, N_b^2)) for ρ in gksl_propagate(H, L_ops, kron(ρ0, ρ_vac), t_max, δ)]
    "maximum Bloch-vector error over t ≤ 10 of Bloch vectors `r` at the times nΔt"
    max_error(r, Δt) = maximum(norm(r[n+1] - r_exact[round(Int, Δt / δ)*n+1]) for n in 0:round(Int, t_max / Δt))

    # (a) `+`: the ACE combination of the two single-bath tensors (Cygorek et al., Nat. Phys. 18, 662 (2022)).
    # (b) multi-operator uniTEMPO with [σx, σz] and the bath correlation matrix diag(α, α); the operators do not commute,
    # so it splits the two couplings in half steps internally.
    Δts = (0.1, 0.05)
    r_plus = Vector{Vector{Float64}}[]
    errors_plus = Float64[]
    errors_multi = Float64[]
    for Δt in Δts
        N = round(Int, t_max / Δt)
        pt1 = uniTEMPO(σx, Δt, α, tol)
        pt2 = uniTEMPO(σz, Δt, α, tol)
        pt = pt1 + pt2
        @test bond_dim(pt) == bond_dim(pt1) * bond_dim(pt2)
        @test pt.delta_t == Δt
        push!(r_plus, bloch.(evolve(pt, ρ0, N; h_s=h_s)))
        push!(errors_plus, max_error(r_plus[end], Δt))
        pt_multi = uniTEMPO([σx, σz], Δt, t -> [α(t) 0; 0 α(t)], tol)
        push!(errors_multi, max_error(bloch.(evolve(pt_multi, ρ0, N; h_s=h_s)), Δt))
        # Trotter error O(Δt²): observed 0.0626·Δt² in (a) and 0.0625–0.0626·Δt² in (b)
        @test errors_plus[end] <= 0.1 * Δt^2
        @test errors_multi[end] <= 0.1 * Δt^2
    end
    # halving Δt divides a Δt² error by 4: observed 4.004 in (a) and 4.006 in (b)
    @test 3.9 <= errors_plus[1] / errors_plus[2] <= 4.1
    @test 3.9 <= errors_multi[1] / errors_multi[2] <= 4.1
    # Richardson extrapolation removes the Δt² term of (a): remainder 1/58 of the Δt = 0.05 error; bound a tenth.
    # (Not for (b), whose remainder at this tol is still 1/5 of that error: the compression at the internal half step.)
    residual = maximum(norm((4 * r_plus[2][2n+1] - r_plus[1][n+1]) / 3 - r_exact[2n+1]) for n in 0:round(Int, t_max / Δts[1]))
    @test residual <= errors_plus[2] / 10

    # (c) `truncate` on the docs example: tol = 1e-8, Δt = 0.05, bond dimension 10 × 10 = 100. The cut changes the
    # dynamics far more than its tol (B13, issue #4): 23–138·√tol for cuts from 1e-5 to 1e-13, and not monotone in the
    # cut. Here 2.3e-2 and 5.4e-3 (23 and 54·√tol) for the cuts at 1e-6 and 1e-8. Checks: the bond dimension falls,
    # the change is at most 100·√tol, and it shrinks from the cut at 1e-6 to the cut at 1e-8.
    pt_docs = uniTEMPO(σx, δ, α, 1e-8) + uniTEMPO(σz, δ, α, 1e-8)
    N = round(Int, t_max / δ)
    r_full = bloch.(evolve(pt_docs, ρ0, N; h_s=h_s))
    changes = Float64[]
    for cut in (1e-6, 1e-8)
        pt_cut = UniformTEMPO.truncate(pt_docs, cut)
        @test bond_dim(pt_cut) < bond_dim(pt_docs)
        r_cut = bloch.(evolve(pt_cut, ρ0, N; h_s=h_s))
        push!(changes, maximum(norm(r_cut[n] - r_full[n]) for n in eachindex(r_full)))
        @test changes[end] <= 100 * sqrt(cut)
    end
    @test changes[2] < changes[1]

    # (d) Time steps: `+` accepts equal steps, and a step with its double, where the tensor with the smaller step acts
    # once on each side of the other, so that the result spans the larger step. Other ratios are rejected.
    pa = uniTEMPO(σx, 0.05, α, 1e-10)
    pb = uniTEMPO(σz, 0.1, α, 1e-10)
    pc = uniTEMPO(σz, 0.075, α, 1e-10)
    @test_throws "time steps should be equal" pa + pc
    # B24 (issue #10): the 2Δt combination is returned with the smaller step, 0.05, so that evolve applies h_s over half
    # of each step (Bloch-vector error 0.32). Marked broken until the fix; with delta_t = 0.1 the error is 6.3e-4,
    # the Trotter error at Δt = 0.1, which the bound 0.1·Δt² of (a) allows.
    @test_broken (pa + pb).delta_t ≈ 0.1
    @test_broken (pb + pa).delta_t ≈ 0.1
    pt_ab = pa + pb
    r_ab = bloch.(evolve(pt_ab, ρ0, round(Int, t_max / pt_ab.delta_t); h_s=h_s))
    @test_broken max_error(r_ab, pt_ab.delta_t) <= 0.1 * 0.1^2
end
