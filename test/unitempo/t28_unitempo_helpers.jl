# T28 (test_plan.md): the internal helpers `degeneracy_filter` and `check_commuting` of `uniTEMPO`. The assertions are
# those of the pre-existing test/test_unitempo.jl (as of b76a018), moved here unchanged when its path and option checks
# were retired as superseded by T12 and T13.
# Runs on its own with `julia --project=. test/unitempo/t28_unitempo_helpers.jl`, or through test/runtests.jl.

using UniformTEMPO
using Test
using Random

@testset "T28: degeneracy_filter and check_commuting" begin
    Random.seed!(1234)

    # check degeneracy filter
    # The values are grouped after rounding a few digits above eps·scale and then restored to an accurate
    # representative, so transpose(s_red) * filter rebuilds them up to that rounding: atol 1e-8 (observed exact,
    # seeds 1–200). One forced degeneracy among 200 values leaves at most 199 unique ones.
    s_vals = rand(200)
    s_vals[4] = s_vals[10] # add degeneracy
    filter, s_red = UniformTEMPO.degeneracy_filter(s_vals)
    @test isapprox((transpose(s_red)*filter)[:], s_vals; atol=1e-8)
    @test size(filter, 1) <= 199

    # check commuting operator check
    # The default tolerance is 100·eps(ftype), relative to the largest norm squared; the perturbations lie below it
    # (commuting) and above it (not commuting), for Float32 and for Float64 at a large scale.
    s1 = Float32.([1 0; 0 -1])
    s2 = Float32.([10 0; 0 1])
    s3 = s1
    @test UniformTEMPO.check_commuting([s1 .+ 1f-6, s2, s3]; ftype=Float32)
    @test !UniformTEMPO.check_commuting([s1 .+ 1f-4, s2, s3]; ftype=Float32)
    s1 = ([0 10; -10 0]) * 1e5
    s2 = ([0 10im; -10im 0]) * 1e5
    @test UniformTEMPO.check_commuting([s1, s2 .+ 1e-13]; ftype=Float64)
    @test !UniformTEMPO.check_commuting([s1, s2 .+ 1e-5]; ftype=Float64)
end
