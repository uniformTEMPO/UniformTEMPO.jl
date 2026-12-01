# Causal TEMPO contraction (one bath layer per time step, memory over the full simulation time) of the network of
# rwa_network.jl with U(1) × Z2 block-sparse tensors (TensorKit, sectors (q, parity): q = charge, parity under the
# reflection j ↔ m + 1 − j). Every tensor is built from the dense one in symmetry-adapted bases and checked to be
# invariant; SVDs are done block by block with one truncation rule for all blocks together.
#
# Conventions. Natural (non-dual) forms, from dense arrays: Ŝ: S ← W ⊗ Z ⊗ S, Ĝ: Z ⊗ W ← Z ⊗ W (path b → a, line
# c → c'). The path index is carried outward through the lines as a covector, so in the sweep it is a leg in the dual
# space Z': Sev: S ⊗ Z' ← W ⊗ S and G: W ⊗ Z' ← Z' ⊗ W are permutations of the natural forms. MPS tensors are maps
# (left bond ⊗ physical) ← right bond; the left bond of the system site and the right bond of the last line are the
# trivial one-dimensional space.
module RWABlocks

using LinearAlgebra, TensorKit, Serialization
import UniformTEMPO: new_rank, psvd
import ..RWANetwork: step_operator, gate_array

export block_influence, block_run, sector_dims, cube_ratio, initial_mps, bond_stats, save_state, load_state

const Sec = U1Irrep ⊠ Z2Irrep
sec(q, p) = U1Irrep(q) ⊠ Z2Irrep(p)
label(s) = (Int(s.sectors[1].charge), Int(s.sectors[2].n))
const V1 = Vect[Sec](sec(0, 0) => 1)

"""
    sym_basis(Q, P) -> U, V

Simultaneous eigenbasis of the charge `Q` (integer eigenvalues) and the mirror `P` (eigenvalues ±1 → parity 0, 1),
columns in TensorKit's dense order of the graded space `V`.
"""
function sym_basis(Q::AbstractMatrix, P::AbstractMatrix)
    sc = max(1, norm(Q))
    @assert norm(Q - Q') < 1e-8 * sc && norm(P - P') < 1e-8 && norm(P * P - I) < 1e-8 && norm(Q * P - P * Q) < 1e-8 * sc "generators are not a commuting hermitian charge and involution"
    F = eigen(Hermitian(Matrix(Q + Q') / 2))
    qs = round.(Int, F.values)
    @assert maximum(abs.(F.values .- qs)) < 1e-8 "charges are not integers"
    cols = Dict{Tuple{Int,Int},Matrix{ComplexF64}}()
    for q in unique(qs)
        Vq = F.vectors[:, qs.==q]
        Fp = eigen(Hermitian(Vq' * (P + P') / 2 * Vq))
        @assert maximum(abs.(abs.(Fp.values) .- 1)) < 1e-8
        for (par, sel) in ((0, Fp.values .> 0), (1, Fp.values .< 0))
            any(sel) && (cols[(q, par)] = Vq * Fp.vectors[:, sel])
        end
    end
    V = Vect[Sec]((sec(q, par) => size(m, 2) for ((q, par), m) in cols)...)
    U = reduce(hcat, [cols[label(s)] for s in sectors(V)])
    @assert norm(U' * U - I) < 1e-9
    return U, V
end

"apply the matrix `M` to the index `k` of `T`"
function modeprod(T::AbstractArray, M::AbstractMatrix, k::Int)
    perm = [k; setdiff(1:ndims(T), k)]
    Tp = permutedims(T, perm)
    R = reshape(M * reshape(Tp, size(Tp, 1), :), size(M, 1), size(Tp)[2:end]...)
    return permutedims(R, invperm(perm))
end
"dense array (outputs first; outputs transformed with U†, inputs with Uᵀ) as an invariant TensorMap"
function symmetric(T::AbstractArray, Uout::Tuple, Uin::Tuple, cod, dom)
    X = ComplexF64.(T)
    for (k, U) in enumerate(Uout)
        X = modeprod(X, Matrix(U'), k)
    end
    for (k, U) in enumerate(Uin)
        X = modeprod(X, Matrix(transpose(U)), length(Uout) + k)
    end
    t = TensorMap(X, cod ← dom)
    err = norm(convert(Array, t) - X) / max(norm(X), 1e-300)
    @assert err < 1e-8 "tensor is not invariant (relative violation $err)"
    return t
end

struct BlockInfluence
    p::Any                       # parts of rwa_network.jl (rwa_parts)
    dt::Float64
    n_c::Int
    US::Matrix{ComplexF64}       # symmetry-adapted bases
    VS::Any
    VZ::Any
    VW::Any
    Sev::Any                     # S ⊗ Z' ← W ⊗ S
    G1::Any                      # identity gate in sweep form
    T1::Vector{Any}              # generators in sweep form
    T2::Matrix{Any}              # symmetrized products of the generators in sweep form (m ≤ m')
    x::Vector{Vector{ComplexF64}} # coefficients of the generators for every layer distance
    closing::Any                 # W ⊗ Z ← 1
    oneZ::Any                    # Z ← 1
    oneW::Any                    # line of a trivial future: 1 ⊗ W ← 1
    zeroW::Any                   # 1 ← W
    ranks::Vector{Any}
end

"""
    block_influence(p, κ, dt)

Symmetric tensors of the network for the parts `p` (`rwa_parts`) and memory coefficients κ (`memory_coefficients`;
κ[k + 1][i, j] must depend on |i − j| only: emitters in a row). Memory cutoff n_c = length(κ) − 1 steps.
"""
function block_influence(p, κ::Vector, dt::Real)
    N, nZ, nW = p.m, p.nZ, p.nW
    n_c = length(κ) - 1
    for k in κ, i in 1:N, j in 1:N
        @assert abs(k[i, j] - k[1, 1+abs(i - j)]) < 1e-12 * max(1, abs(k[1, 1])) "κ must depend on |i - j| only"
    end
    US, VS = sym_basis(p.QS, p.PS)
    UZ, VZ = sym_basis(p.QZ, p.PZ)
    UW, VW = sym_basis(p.QW, p.PW)
    Sn = symmetric(step_operator(p, κ[1]), (US,), (UW, UZ, US), VS, VW ⊗ VZ ⊗ VS)      # [s'; c e s]
    Sev = permute(Sn, ((1, 3), (2, 4)))
    # generators of the memory gates, one pair per distance Δ = |i − j|: X = Σ_Δ (−κ(Δ) TA_Δ + κ(Δ)* TB_Δ)
    gens = Any[]
    for Δ in 0:N-1, part in 1:2
        X = zeros(ComplexF64, nZ, nW, nZ, nW)
        for i in 1:N, j in 1:N
            abs(i - j) == Δ || continue
            X .+= reshape(p.MZ[(part-1)*N+j], nZ, 1, nZ, 1) .* reshape(p.MW[(part-1)*N+i], 1, nW, 1, nW)
        end
        push!(gens, symmetric(X, (UZ, UW), (UZ, UW), VZ ⊗ VW, VZ ⊗ VW))
    end
    sweep(t) = permute(t, ((2, 3), (1, 4)))
    m = length(gens)
    T1 = Any[sweep(g) for g in gens]
    T2 = Matrix{Any}(undef, m, m)
    for a in 1:m, b in a:m
        T2[a, b] = sweep((gens[a] * gens[b] + gens[b] * gens[a]) / 2)
    end
    G1 = sweep(id(ComplexF64, VZ ⊗ VW))
    x = [reduce(vcat, [[-k[1, 1+Δ], conj(k[1, 1+Δ])] for Δ in 0:N-1]) for k in κ[2:end]]
    Gc = gate_array(p, κ[n_c+1])                                                       # [a, c', b, c]
    cl = reshape(reshape(Gc, nZ * nW, nZ * nW) * kron(p.oneW, p.oneZ), nZ, nW)             # [a, c']
    closing = symmetric(reshape(permutedims(cl, (2, 1)), nW, nZ, 1), (UW, UZ), (ones(1, 1),), VW ⊗ VZ, V1)
    oneZ = symmetric(reshape(p.oneZ, nZ, 1), (UZ,), (ones(1, 1),), VZ, V1)
    oneW = symmetric(reshape(p.oneW, 1, nW, 1), (ones(1, 1), UW), (ones(1, 1),), V1 ⊗ VW, V1)
    zeroW = symmetric(reshape(p.zeroW, 1, nW), (ones(1, 1),), (UW,), V1, VW)
    return BlockInfluence(p, dt, n_c, US, VS, VZ, VW, Sev, G1, T1, T2, x, closing, oneZ, oneW, zeroW, Any[nothing for _ in 1:n_c+1])
end

"memory gate of layer distance k in sweep form: 1 + X + X²/2"
function gate(inf::BlockInfluence, k::Int)
    x = inf.x[k]
    G = copy(inf.G1)
    for a in eachindex(x)
        axpy!(x[a], inf.T1[a], G)
        for b in a:length(x)
            axpy!((a == b ? 0.5 : 1.0) * x[a] * x[b], inf.T2[a, b], G)
        end
    end
    return G
end

"dimensions of a bond space by sector"
sector_dims(V) = Dict(label(s) => dim(V, s) for s in sectors(V))
"Σ_q χ_q³ / χ³ of a bond space: cost of a block decomposition relative to the dense one"
cube_ratio(V) = sum(dim(V, s)^3 for s in sectors(V)) / dim(V)^3

const LOW_RANK_RETRIES = Ref(0)

"SVD of one block: full, or through a randomized projection onto `r` dimensions"
function block_svd(b::AbstractMatrix, r::Int)
    m, n = size(b)
    if r <= 0 || min(m, n) <= 64 || 2 * max(10, r) >= min(m, n)
        F = svd(Matrix(b))
        return (; U=F.U, s=F.S, Vh=F.Vt, r=0)
    end
    Uq = try
        psvd(Matrix(b); rank=max(10, r))[1]
    catch e
        e isa LinearAlgebra.LAPACKException || rethrow()
        return block_svd(b, 0)
    end
    F = svd(Uq' * b)
    return (; U=Uq * F.U, s=F.S, Vh=F.Vt, r=max(10, r))
end

"""
    svd_rel(t, tol; guess=nothing) -> U, S, Vh, kept

Truncated SVD of the map `t` with the relative rule of the package (`new_rank`, `:rel`) applied to the singular values of
all blocks together: the smallest ones are discarded as long as their sum stays below tol × the sum of all, and values
below 64 eps × the largest are always discarded. With `guess` (sector => expected rank; sectors without an entry start at 16)
the blocks are decomposed through a randomized projection, repeated with twice the rank for every
block in which all values found survive the truncation (`LOW_RANK_RETRIES` counts these). `kept`: sector => rank.
"""
function svd_rel(t, tol::Real; guess=nothing)
    blks = Dict(c => b for (c, b) in blocks(t) if min(size(b)...) > 0)
    dec = Dict(c => block_svd(b, isnothing(guess) ? 0 : get(guess, c, 16)) for (c, b) in blks)
    local cut
    while true
        vals = sort(reduce(vcat, [d.s for d in values(dec)]); rev=true)
        rank_numerical = something(findlast(>(64 * eps(Float64) * vals[1]), vals), 1)
        cut = vals[min(new_rank(vals, tol, :rel), rank_numerical)] * (1 - 1e-12)
        # a projected block is resolved if something of it was truncated or the projection found fewer than r directions
        open = [c for (c, d) in dec if d.r > 0 && length(d.s) >= d.r && count(>=(cut), d.s) == length(d.s)]
        isempty(open) && break
        for c in open
            LOW_RANK_RETRIES[] += 1
            dec[c] = block_svd(blks[c], 2 * dec[c].r)
        end
    end
    kept = Dict(c => count(>=(cut), d.s) for (c, d) in dec)
    filter!(kv -> kv[2] > 0, kept)
    Vn = Vect[Sec](kept...)
    U = zeros(ComplexF64, codomain(t) ← Vn)
    S = zeros(ComplexF64, Vn ← Vn)
    Vh = zeros(ComplexF64, Vn ← domain(t))
    for (c, k) in kept
        d = dec[c]
        block(U, c) .= view(d.U, :, 1:k)
        block(S, c) .= Diagonal(d.s[1:k])
        block(Vh, c) .= view(d.Vh, 1:k, :)
    end
    return U, S, Vh, kept
end

"one bath layer (= one time step) contracted into mps = [ρ, L_1, ..., L_K]; returns the log of the norm divided out"
function block_layer!(mps::Vector, inf::BlockInfluence, n_lines::Int, tol::Real)
    K = length(mps) - 1
    @assert n_lines == K || n_lines == K - 1
    # 1. system site: absorb the first line, emit the path covector
    @tensor θ[x s e; z] := inf.Sev[s e; c s0] * mps[1][x s0; y] * mps[2][y c; z]
    U, S, Vh = svd_rel(permute(θ, ((1, 2), (3, 4))), tol)
    new = Any[U]
    nrm = norm(S)
    log_norm = log(nrm)
    M = permute(S * Vh, ((1, 2), (3,))) / nrm
    # 2. pass the path covector through the remaining lines
    for k in 1:K-1
        G = gate(inf, k)
        line = mps[k+2]
        @tensor θk[x c2 b; z] := M[x a; y] * line[y c; z] * G[c2 b; a c]
        # rank guess per sector: the bond of the next line in the previous layer (the lines move one site per layer)
        prev = k + 1 <= length(inf.ranks) ? inf.ranks[k+1] : nothing
        guess = isnothing(prev) ? nothing : Dict(c => r + 10 + r ÷ 8 for (c, r) in prev)
        U, S, Vh, kept = svd_rel(permute(θk, ((1, 2), (3, 4))), tol; guess=guess)
        k <= length(inf.ranks) && (inf.ranks[k] = kept)
        push!(new, U)
        nrm = norm(S)
        log_norm += log(nrm)
        M = permute(S * Vh, ((1, 2), (3,))) / nrm
    end
    # 3. open the line K steps ahead, or sum out the path index at the end of the simulation
    if n_lines == K
        @tensor Ln[x c; z t] := M[x a; z] * inf.closing[c a; t]
        push!(new, removeunit(Ln, 4))
    else
        @tensor m[x; z t] := M[x a; z] * inf.oneZ[a; t]
        new[end] = new[end] * removeunit(m, 3)
    end
    # 4. compress back to the system site
    for i in length(new):-1:2
        U, S, Vh = svd_rel(permute(new[i], ((1,), (2, 3))), tol)
        new[i] = permute(Vh, ((1, 2), (3,)))
        new[i-1] = new[i-1] * (U * S)
    end
    nrm = norm(new[1])
    new[1] = new[1] / nrm
    resize!(mps, length(new))
    mps .= new
    return log_norm + log(nrm)
end

"MPS of the initial product state: the system site and `n_lines` trivial future lines"
function initial_mps(inf::BlockInfluence, ρ0::AbstractMatrix, n_lines::Int)
    d2 = inf.p.d^2
    v0 = inf.US' * ComplexF64.(ρ0[:])
    mps = Any[symmetric(reshape(v0, 1, :, 1), (ones(1, 1), Matrix{ComplexF64}(I, d2, d2)), (ones(1, 1),), V1 ⊗ inf.VS, V1)]
    append!(mps, [copy(inf.oneW) for _ in 1:n_lines])
    return mps
end

"statistics of the largest bond: (χ, Σχ_q³/χ³, number of sectors, dimensions by sector)"
function bond_stats(mps::Vector)
    Vmax = argmax(dim, [domain(a)[1] for a in mps])
    return (; χ=dim(Vmax), cube=cube_ratio(Vmax), sectors=length(collect(sectors(Vmax))), dims=sector_dims(Vmax))
end

# checkpoints in plain data (sector labels, dimensions and block matrices), independent of TensorKit's own types
dims_of(V) = [(label(s)..., dim(V, s)) for s in sectors(V)]
space_of(d) = Vect[Sec]((sec(q, p) => n for (q, p, n) in d)...)
pack(t) = (; left=dims_of(codomain(t)[1]), right=dims_of(domain(t)[1]), blocks=Dict(label(c) => Matrix(b) for (c, b) in blocks(t)))
function unpack(x, P)
    t = zeros(ComplexF64, space_of(x.left) ⊗ P ← space_of(x.right))
    for (c, b) in blocks(t)
        haskey(x.blocks, label(c)) || continue
        @assert size(b) == size(x.blocks[label(c)]) "checkpoint block does not fit the space"
        b .= x.blocks[label(c)]
    end
    return t
end
"""
    save_state(file, mps, inf, meta)

Write the contraction state (MPS, rank guesses of `inf`, and the named tuple `meta`) to `file`, tensor by tensor, through
a temporary file. `load_state(file, inf) -> mps, meta` restores it (and the rank guesses in `inf`).
"""
function save_state(file::AbstractString, mps::Vector, inf::BlockInfluence, meta)
    open(file * ".tmp", "w") do io
        serialize(io, meta)
        serialize(io, [isnothing(r) ? nothing : Dict(label(c) => k for (c, k) in r) for r in inf.ranks])
        serialize(io, length(mps))
        for t in mps
            serialize(io, pack(t))
        end
    end
    mv(file * ".tmp", file; force=true)
end
function load_state(file::AbstractString, inf::BlockInfluence)
    open(file, "r") do io
        meta = deserialize(io)
        ranks = deserialize(io)
        inf.ranks .= [isnothing(r) ? nothing : Dict(sec(q, p) => k for ((q, p), k) in r) for r in ranks]
        n = deserialize(io)
        mps = Any[unpack(deserialize(io), i == 1 ? inf.VS : inf.VW) for i in 1:n]
        return mps, meta
    end
end

"reduced density matrix (up to the stored norm): all lines at the origin"
function block_readout(mps::Vector, inf::BlockInfluence)
    R = id(ComplexF64, V1)
    log_scale = 0.0
    for i in length(mps):-1:2
        @tensor Rn[x t; z] := mps[i][x c; y] * inf.zeroW[t; c] * R[y; z]
        R = removeunit(Rn, 2)
        nrm = norm(R); R = R / nrm; log_scale += log(nrm)
    end
    v = vec(convert(Array, mps[1] * R))
    d = inf.p.d
    return reshape(inf.US * v, d, d), log_scale
end

"""
    block_run(inf, tol, ρ0, n; callback) -> ρ_t, χ_t, stats

Run of n time steps (no system Hamiltonian). `stats[i]` = (χ, Σχ_q³/χ³, number of sectors) of the largest bond after
step i.
"""
function block_run(inf::BlockInfluence, tol::Real, ρ0::AbstractMatrix, n::Int; callback=nothing)
    p = inf.p
    v0 = inf.US' * ComplexF64.(ρ0[:])
    mps = Any[symmetric(reshape(v0, 1, :, 1), (ones(1, 1), Matrix{ComplexF64}(I, p.d^2, p.d^2)), (ones(1, 1),), V1 ⊗ inf.VS, V1)]
    remaining = n
    append!(mps, [copy(inf.oneW) for _ in 1:min(inf.n_c, remaining)])
    log_norm = 0.0
    ρ_t = [ComplexF64.(ρ0)]
    χ_t = Int[]
    stats = []
    for i in 1:n
        remaining -= 1
        log_norm += block_layer!(mps, inf, min(inf.n_c, remaining), tol)
        ρ_r, log_scale = block_readout(mps, inf)
        push!(ρ_t, exp(log_norm + log_scale) * ρ_r)
        Vmax = argmax(dim, [domain(a)[1] for a in mps])
        push!(χ_t, dim(Vmax))
        push!(stats, (; χ=dim(Vmax), cube=cube_ratio(Vmax), sectors=length(collect(sectors(Vmax))), dims=sector_dims(Vmax)))
        isnothing(callback) || callback(i, ρ_t[end], χ_t[end], stats[end])
    end
    return ρ_t, χ_t, stats
end

end # module
