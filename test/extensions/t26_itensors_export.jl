# T26 (test_plan.md): the ITensors extension, `to_ITensor` and `UniformPTMPOITensor` (examples/itensors_export.jl).
# ITensors is a weak dependency, installed by the test target: the file runs through `Pkg.test()`, or on its own in an
# environment that has ITensors; test/runtests.jl skips it when ITensors cannot be loaded.

using UniformTEMPO
using ITensors
using Test
using LinearAlgebra
using Random

@testset "T26: ITensors export" begin
    Random.seed!(26)

    # (a) Loading ITensors defines and exports UniformPTMPOITensor.
    @test isdefined(UniformTEMPO, :UniformPTMPOITensor)
    @test Base.isexported(UniformTEMPO, :UniformPTMPOITensor)
    # B29 (issue #13): the type is defined in the extension and `@eval`ed into UniformTEMPO from its `__init__`, which
    # breaks the precompilation of packages that load both UniformTEMPO and ITensors. Broken until the type is defined
    # in src/.
    @test_broken parentmodule(UniformTEMPO.UniformPTMPOITensor) === UniformTEMPO

    # the process tensor of T12(a): σz coupling, α(t) = g² exp(-κ|t| - iΩt) with g = 0.5, κ = Ω = 1, Δt = 0.1
    α(t) = 0.25 * exp(-abs(t) - im * t)
    pt = uniTEMPO([1 0; 0 -1], 0.1, α, 1e-7)
    χ, s = bond_dim(pt), pt.s_dim
    pti = to_ITensor(pt; tags=["dephasing"])
    @test pti isa UniformTEMPO.UniformPTMPOITensor
    @test pti.s_dim == s && pti.delta_t == pt.delta_t

    # (b) Indices and data. q carries (aux', sys', aux, sys), the order of pt.q (aux-out, sys-out, aux-in, sys-in),
    # and the entries are copied exactly.
    i_a = only(inds(pti.v_r))
    i_s = only(inds(pti.cmb; tags="LiouvilleSite"))
    i_p = only(inds(pti.cmb; tags="Site+"))
    i_m = only(inds(pti.cmb; tags="Site-"))
    @test dim(i_a) == χ && dim(i_s) == s^2 && dim(i_p) == s && dim(i_m) == s
    @test hastags(i_a, "AuxBathSite,dephasing") && hastags(i_s, "LiouvilleSite,dephasing")
    @test hastags(i_p, "Site+,dephasing") && hastags(i_m, "Site-,dephasing")
    @test hassameinds(pti.q, (i_a', i_s', i_a, i_s))
    @test inds(pti.v_l) == (i_a,)
    @test Array(pti.q, i_a', i_s', i_a, i_s) == pt.q
    @test Array(pti.v_r, i_a) == pt.v_r
    @test Array(pti.v_l, i_a) == pt.v_l[:]
    # cmb maps the Liouville index μ = i + (j - 1)s (column-major) to the pair (i, j) of ρ[i, j]
    cmb = Array(pti.cmb, i_s, i_p, i_m)
    @test all(cmb[i+(j-1)*s, k, l] == (i == k && j == l) for i in 1:s, j in 1:s, k in 1:s, l in 1:s)

    # (c) Five steps of contraction reproduce evolve, with q in Liouville form and in Hilbert-space form (as in the
    # example); floating point only (observed 3e-16).
    A = randn(ComplexF64, s, s)
    ρ0 = A * A' / tr(A * A')
    n = 5
    ρ_ref = evolve(pt, ρ0, n)
    x = ITensor(ρ0[:], i_s) * pti.v_r
    for k in 1:n
        x = noprime(pti.q * x)
        @test reshape(Array(x * pti.v_l, i_s), s, s) ≈ ρ_ref[k+1] atol = 1e-12
    end
    q_hilbert = pti.q * pti.cmb * pti.cmb'
    x = ITensor(ρ0, i_p, i_m) * pti.v_r
    for k in 1:n
        x = noprime(q_hilbert * x)
        @test Array(x * pti.v_l, i_p, i_m) ≈ ρ_ref[k+1] atol = 1e-12
    end
end
