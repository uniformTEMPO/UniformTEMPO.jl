# Reduced TEMPO network for m two-level emitters with rotating-wave coupling to a common zero-temperature bath, one bath
# layer per time step. The coupling operators σ⁻_j, σ⁺_j enter directly (no split into σx, σy), as polynomials of
# degree ≤ 2 in the superoperators
#   path variables  a_j = L[σ⁻_j], b_j = R[σ⁺_j],
#   line variables  u_i = L[σ⁺_i] − R[σ⁺_i], v_i = L[σ⁻_i] − R[σ⁻_i]
# (L, R: left and right multiplication). Every monomial has a definite charge (number of σ⁺ minus number of σ⁻
# factors), which all gates conserve (U(1)), and for emitters in a row the reflection j ↔ m + 1 − j maps every leg onto
# itself (Z2). This file builds the bath-independent parts, the symmetry generators on every leg, and the dense gates;
# rwa_blocks.jl turns them into block-sparse tensors.
module RWANetwork

using LinearAlgebra
import UniformTEMPO: compute_η

export rwa_parts, memory_coefficients, gate_array, step_operator

# polynomials of degree ≤ 2 in the monomial basis
struct Poly
    nvar::Int
    expo::Vector{Vector{Int}}
end
function Poly(nvar::Int)
    expo = [zeros(Int, nvar)]
    for a in 1:nvar
        e = zeros(Int, nvar); e[a] = 1; push!(expo, e)
    end
    for a in 1:nvar, b in a:nvar
        e = zeros(Int, nvar); e[a] += 1; e[b] += 1; push!(expo, e)
    end
    return Poly(nvar, expo)
end
Base.length(p::Poly) = length(p.expo)
"multiplication by the variable `a`, products of degree 3 dropped"
function mult(p::Poly, a::Int)
    idx = Dict(e => i for (i, e) in enumerate(p.expo))
    M = zeros(length(p), length(p))
    for (j, e) in enumerate(p.expo)
        sum(e) < 2 || continue
        e2 = copy(e); e2[a] += 1
        M[idx[e2], j] = 1
    end
    return M
end
"symmetrized product of the operators `ops` for every monomial"
function evaluate(p::Poly, ops::Vector{<:AbstractMatrix})
    out = Matrix{ComplexF64}[]
    for e in p.expo
        v = findall(>(0), e)
        if isempty(v)
            push!(out, Matrix{ComplexF64}(I, size(ops[1])...))
        elseif sum(e) == 1
            push!(out, Matrix{ComplexF64}(ops[v[1]]))
        else
            a, b = length(v) == 1 ? (v[1], v[1]) : (v[1], v[2])
            push!(out, (ops[a] * ops[b] + ops[b] * ops[a]) / 2)
        end
    end
    return out
end
"linear action on the polynomials of a linear map of the variables x_a → Σ_b S[b, a] x_b (algebra homomorphism)"
function substitution(p::Poly, S::AbstractMatrix)
    idx = Dict(e => i for (i, e) in enumerate(p.expo))
    T = zeros(eltype(S), length(p), length(p))
    for (j, e) in enumerate(p.expo)
        v = reduce(vcat, [fill(a, e[a]) for a in 1:p.nvar]; init=Int[])
        if isempty(v)
            T[1, j] = 1
        elseif length(v) == 1
            for b in 1:p.nvar
                f = zeros(Int, p.nvar); f[b] = 1
                T[idx[f], j] += S[b, v[1]]
            end
        else
            for b in 1:p.nvar, c in 1:p.nvar
                f = zeros(Int, p.nvar); f[b] += 1; f[c] += 1
                T[idx[f], j] += S[b, v[1]] * S[c, v[2]]
            end
        end
    end
    return T
end

"""
    reduce_leg(ev, deg) -> to_poly, to_red

Leg basis: a polynomial f is measured by the Hilbert-Schmidt norm of its operator together with its value at the
origin. Polynomials of zero norm must have degree 2 (asserted): every gate maps them to zero, so dropping them is
exact. With the SVD (ev; origin) = U Σ V†: reduced coordinates y = Σ V† f, polynomial of y: V Σ⁻¹ y.
"""
function reduce_leg(ev, deg)
    n = length(ev)
    A = vcat(reduce(hcat, vec.(ev)), transpose((1:n) .== 1))
    F = svd(A)                                   # thin SVD: V is n × n and also holds the null vectors
    keep = F.S .> 1e-10 * F.S[1]
    @assert norm(F.V[deg.<2, .!keep]) < 1e-9 "a polynomial of degree < 2 vanishes as an operator"
    return F.V[:, keep] ./ transpose(F.S[findall(keep)]), F.S[findall(keep)] .* F.V[:, keep]'
end

"""
    rwa_parts(m)

Everything that does not depend on the bath, for m two-level emitters (|1⟩ = excited = first basis state, emitter 1
the leftmost Kronecker factor): the superoperators A_j = L[σ⁻_j], B_j = R[σ⁺_j], U_i, V_i, the reduced leg bases
(dimensions `nZ` path, `nW` line) with the operators `evZ`, `evW` of their basis polynomials, the multiplications `MZ`,
`MW` by the variables, the constant polynomials `oneZ`, `oneW`, the origin functionals `zeroZ`, `zeroW`, and the
symmetry generators on every leg: `QS`, `QZ`, `QW` (charge) and `PS`, `PZ`, `PW` (reflection j ↔ m + 1 − j).
"""
function rwa_parts(m::Int)
    d = 2^m
    Id = Matrix{ComplexF64}(I, d, d)
    sm1 = ComplexF64[0 0; 1 0]                              # σ⁻ = |g⟩⟨e|, e = first basis state
    on_site(op, i) = reduce(kron, [j == i ? op : Matrix{ComplexF64}(I, 2, 2) for j in 1:m])
    sm = [on_site(sm1, i) for i in 1:m]
    sp = [Matrix(s') for s in sm]
    Lm(A) = kron(Id, A)                                      # vec(Aρ) = (1 ⊗ A) vec(ρ)
    Rm(A) = kron(transpose(A), Id)                           # vec(ρA) = (Aᵀ ⊗ 1) vec(ρ)
    A, B = [Lm(s) for s in sm], [Rm(s) for s in sp]
    U, V = [Lm(s) - Rm(s) for s in sp], [Lm(s) - Rm(s) for s in sm]
    Z, W = Poly(2m), Poly(2m)
    evZ0, evW0 = evaluate(Z, vcat(A, B)), evaluate(W, vcat(U, V))
    chargeZ = [-sum(e[1:m]) + sum(e[m+1:2m]) for e in Z.expo]   # path a −1, b +1
    chargeW = [sum(e[1:m]) - sum(e[m+1:2m]) for e in W.expo]    # line u +1, v −1
    σZ, πZ = reduce_leg(evZ0, sum.(Z.expo))
    σW, πW = reduce_leg(evW0, sum.(W.expo))
    nZ, nW = size(σZ, 2), size(σW, 2)
    evZ = [sum(σZ[e, k] * evZ0[e] for e in axes(σZ, 1)) for k in 1:nZ]
    evW = [sum(σW[c, k] * evW0[c] for c in axes(σW, 1)) for k in 1:nW]
    MZ = [πZ * mult(Z, a) * σZ for a in 1:2m]
    MW = [πW * mult(W, a) * σW for a in 1:2m]
    # charge on the system site: [N, ·] with the excitation number N
    Nop = sum(sp[i] * sm[i] for i in 1:m)
    QS = Lm(Nop) - Rm(Nop)
    QZ, QW = πZ * Diagonal(chargeZ) * σZ, πW * Diagonal(chargeW) * σW
    # reflection: permutation of the emitters
    Π = zeros(d, d)
    for s in 0:d-1
        bits = digits(s; base=2, pad=m)                      # reversing the bit string swaps j ↔ m + 1 − j
        Π[1+sum(bits[m+1-k] * 2^(k - 1) for k in 1:m), 1+s] = 1
    end
    PS = kron(transpose(Π), Π)                               # ρ → Π ρ Π
    perm = zeros(2m, 2m)
    for j in 1:m
        perm[m+1-j, j] = 1; perm[2m+1-j, m+j] = 1
    end
    PZ, PW = πZ * substitution(Z, perm) * σZ, πW * substitution(W, perm) * σW
    # check: substituting the operators into the monomials commutes with both symmetries
    for k in 1:nZ
        @assert norm(QS * evZ[k] - evZ[k] * QS - sum(QZ[k2, k] * evZ[k2] for k2 in 1:nZ)) < 1e-9
        @assert norm(PS * evZ[k] * PS - sum(PZ[k2, k] * evZ[k2] for k2 in 1:nZ)) < 1e-9
    end
    for k in 1:nW
        @assert norm(QS * evW[k] - evW[k] * QS - sum(QW[k2, k] * evW[k2] for k2 in 1:nW)) < 1e-9
        @assert norm(PS * evW[k] * PS - sum(PW[k2, k] * evW[k2] for k2 in 1:nW)) < 1e-9
    end
    return (; m, d, sm, sp, A, B, U, V, nZ, nW, evZ, evW, MZ, MW, oneZ=πZ[:, 1], oneW=πW[:, 1], zeroZ=σZ[1, :], zeroW=σW[1, :],
            QS, QZ, QW, PS, PZ, PW)
end

"κ[k + 1][i, j] = η_k of the bath correlation K_ij for k = 0..n_c (k = 0: time-local term), `kernel(t, i, j)`"
function memory_coefficients(kernel::Function, m::Int, dt::Real, n_c::Int)
    κ = [zeros(ComplexF64, m, m) for _ in 0:n_c]
    for i in 1:m, j in 1:m
        η = compute_η(t -> kernel(t, i, j), dt, n_c)
        for k in 0:n_c
            κ[k+1][i, j] = η[k+1]
        end
    end
    return κ
end

"generator X of a memory gate on (path ⊗ line), as the array X[a, c', b, c] (path b → a, line c → c')"
function gate_generator(p, κ::AbstractMatrix)
    m = p.m
    X = zeros(ComplexF64, p.nZ, p.nW, p.nZ, p.nW)
    for i in 1:m, j in 1:m
        X .-= κ[i, j] .* reshape(p.MZ[j], p.nZ, 1, p.nZ, 1) .* reshape(p.MW[i], 1, p.nW, 1, p.nW)
        X .+= conj(κ[i, j]) .* reshape(p.MZ[m+j], p.nZ, 1, p.nZ, 1) .* reshape(p.MW[m+i], 1, p.nW, 1, p.nW)
    end
    return X
end
"memory gate exp(X) = 1 + X + X²/2 (exact in the truncated algebra) as the array G[a, c', b, c]"
function gate_array(p, κ::AbstractMatrix)
    n = p.nZ * p.nW
    X = reshape(gate_generator(p, κ), n, n)
    return reshape(I + X + X * X / 2, p.nZ, p.nW, p.nZ, p.nW)
end
"superoperators of one time step, Sev[s', c, e, s] = E^(1/2) (W_c Z_e + Z_e W_c)/2 E^(1/2) with the time-local term E"
function step_operator(p, κ0::AbstractMatrix)
    m = p.m
    Oloc = -sum(κ0[i, j] * p.U[i] * p.A[j] - conj(κ0[i, j]) * p.V[i] * p.B[j] for i in 1:m, j in 1:m)
    Eh = exp(Oloc / 2)
    Sev = zeros(ComplexF64, p.d^2, p.nW, p.nZ, p.d^2)
    for c in 1:p.nW, e in 1:p.nZ
        Sev[:, c, e, :] = Eh * (p.evW[c] * p.evZ[e] + p.evZ[e] * p.evW[c]) / 2 * Eh
    end
    return Sev
end

end # module
