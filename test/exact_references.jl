# Exact references for the SciPost test suite (D1 in test_plan.md): small dense-matrix constructions that use
# plain linear algebra only and never call UniformTEMPO, so that tests compare the package against something
# it did not produce. Every test file includes this file with
#     isdefined(@__MODULE__, :lindbladian) || include(joinpath(@__DIR__, "..", "exact_references.jl"))
# so that the definitions are made once per session (re-including would print method-overwrite warnings).
# Conventions: system ⊗ bath is ordered as kron(system, bath); vectorisation is column-major, vec(ρ) = ρ[:].

using LinearAlgebra
using Random

"""
    annihilation(N)

Bosonic annihilation operator truncated to the `N` lowest Fock states, `a|k⟩ = √k |k-1⟩`.
"""
function annihilation(N)
    a = zeros(ComplexF64, N, N)
    for k in 1:N-1
        a[k, k+1] = sqrt(k)
    end
    return a
end

"""
    superoperator(f, d)

Matrix of the linear map `f` acting on `d × d` matrices, in the column-major vectorisation: column `k + (l-1)d`
is `vec(f(E_kl))` with `E_kl = |k⟩⟨l|`, so that `vec(f(ρ)) == superoperator(f, d) * vec(ρ)`.
"""
function superoperator(f, d)
    S = zeros(ComplexF64, d^2, d^2)
    for l in 1:d, k in 1:d
        E = zeros(ComplexF64, d, d)
        E[k, l] = 1
        S[:, k+(l-1)*d] = vec(f(E))
    end
    return S
end

"""
    lindbladian(H, L_ops)

GKSL generator `𝓛ρ = -i[H, ρ] + Σ_L (LρL† - {L†L, ρ}/2)` as a matrix acting on `vec(ρ)`, built from the matrix form of
the master equation with `superoperator` (not from Kronecker-product identities).
"""
function lindbladian(H, L_ops)
    dissipator(ρ) = sum(L * ρ * L' - (L' * L * ρ + ρ * L' * L) / 2 for L in L_ops; init=zero(ρ))
    return superoperator(ρ -> -im * (H * ρ - ρ * H) + dissipator(ρ), size(H, 1))
end

"""
    ptrace_bath(ρ, d_s, d_b)

Partial trace over the bath of a system-bath matrix `ρ` ordered as `kron(system, bath)`, with system dimension `d_s`
and bath dimension `d_b`.
"""
function ptrace_bath(ρ, d_s, d_b)
    return [sum(ρ[(i-1)*d_b+b, (j-1)*d_b+b] for b in 1:d_b) for i in 1:d_s, j in 1:d_s]
end

"""
    random_density_matrix(d)

Random full-rank `d × d` density matrix `AA†/tr(AA†)` with a complex Gaussian `A` (seed with `Random.seed!` first).
"""
function random_density_matrix(d)
    A = randn(ComplexF64, d, d)
    return A * A' / tr(A * A')
end

"""
    random_hermitian(d)

Random `d × d` Hermitian matrix `(A + A†)/2` with a complex Gaussian `A` (seed with `Random.seed!` first).
"""
function random_hermitian(d)
    A = randn(ComplexF64, d, d)
    return (A + A') / 2
end
