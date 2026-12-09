using UniformTEMPO
using Test

# SciPost test suite: one file per test ID of test_plan.md, one folder per source area. The tests that predated it
# (as of b76a018) were retired as superseded, except the helper checks now in T28 and T29.
# Every file also runs on its own, e.g. `julia --project=. test/unitempo/t01_compute_eta.jl`.

@testset "unitempo" begin
    include("unitempo/t01_compute_eta.jl")
    include("unitempo/t12_unitempo_paths.jl")
    include("unitempo/t13_unitempo_options.jl")
    include("unitempo/t14_unitempo_commuting.jl")
    include("unitempo/t28_unitempo_helpers.jl")
end

@testset "process_tensors" begin
    include("process_tensors/t02_constructors.jl")
    include("process_tensors/t03_trivial_process_tensor.jl")
    include("process_tensors/t04_time_dependent_hamiltonian.jl")
    include("process_tensors/t05_channel.jl")
    include("process_tensors/t06_algebra.jl")
    include("process_tensors/t07_truncate.jl")
    include("process_tensors/t08_spectrum.jl")
    include("process_tensors/t09_steadystate.jl")
    include("process_tensors/t10_process_tensor.jl")
    include("process_tensors/t11_floquet_process_tensor.jl")
    include("process_tensors/t25_fourier_schur.jl")
    include("process_tensors/t29_uniform_mps_helpers.jl")
end

@testset "physics_benchmarks" begin
    include("physics_benchmarks/t15_pure_dephasing.jl")
    include("physics_benchmarks/t16_spin_boson_lorentzian.jl")
    include("physics_benchmarks/t17_steadystate_pseudomode.jl")
    include("physics_benchmarks/t18_two_time_correlations.jl")
    include("physics_benchmarks/t19_fourier_correlations.jl")
    include("physics_benchmarks/t20_multi_time_fourier.jl")
    include("physics_benchmarks/t21_two_independent_baths.jl")
    include("physics_benchmarks/t22_jaynes_cummings_thermal.jl")
    include("physics_benchmarks/t23_fdt_ohmic.jl")
    include("physics_benchmarks/t24_combine_variants.jl")
end

# Extension tests (decided at T26): they need the weak dependencies, which the test target installs, so they run under
# `Pkg.test()`. With `julia --project=. test/runtests.jl` they are skipped when the package cannot be loaded.
@testset "extensions" begin
    if Base.find_package("ITensors") === nothing
        @info "ITensors is not available: T26 skipped. Run `Pkg.test()` to include the extension tests."
    else
        include("extensions/t26_itensors_export.jl")
    end
    # T27 loads OrdinaryDiffEq, which switches the local_channel backend for the session (K2): it runs last and
    # restores the backend at its end (D3).
    if Base.find_package("OrdinaryDiffEq") === nothing
        @info "OrdinaryDiffEq is not available: T27 skipped. Run `Pkg.test()` to include the extension tests."
    else
        include("extensions/t27_ode_backend.jl")
    end
end
