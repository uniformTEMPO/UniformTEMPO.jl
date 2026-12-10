# convergence of the spin-boson dynamics over a grid of Trotter steps Δt and SVD tolerances tol,
# with the convergence routine of UniformTEMPO (submodule `UniformTEMPO.Convergence`)

using UniformTEMPO
using UniformTEMPO.Convergence
using LinearAlgebra
import SpecialFunctions.zeta, SpecialFunctions.gamma
using Plots

# model as in `examples/spin_boson_fdt.jl`: Ohmic bath (s = 1) with cutoff ω_c, at inverse temperature β
s = 1; ω_c = 5; α = 0.2; β = 1;
bcf_0(t) = α / pi * gamma(s + 1) * (ω_c / (1 + im * ω_c * t))^(s + 1);
bcf_th(t) = 2 * α / (pi * β^(s + 1)) * gamma(s + 1) * real(zeta(s + 1, (1 + β * ω_c + im * ω_c * t) / (β * ω_c)));
bcf(t) = bcf_0(t) + bcf_th(t);

σx = [0 1; 1 0]; # coupling operator
σz = [1 0; 0 -1]; # system Hamiltonian
ρ_0 = [1 0; 0 0];

# bcf is a Julia function and is not stored with the run: describe the model for the record
model = Dict("spectral_density" => "ohmic", "s" => s, "α" => α, "ω_c" => ω_c, "β" => β, "coupling" => "σx", "h_s" => "σz");

# the grid: Trotter steps, and SVD tolerances from loose to tight
delta_ts = [0.2, 0.1, 0.05];
tols = [1e-5, 1e-6, 1e-7, 1e-8];

# The observable ⟨σz⟩(t). Different Δt can only be compared at the same physical times,
# so it is evaluated at times that are multiples of every Δt of the grid.
t_eval = 0:0.2:5;
function sz(pt)
    ρ_t = evolve(pt, ρ_0, round(Int, last(t_eval) / pt.delta_t); h_s=σz)
    stride = round(Int, step(t_eval) / pt.delta_t)
    return [real(tr(σz * ρ)) for ρ in ρ_t[1:stride:end]]
end

# The run computes uniTEMPO(σx, Δt, bcf, tol; max_rank=130) and sz(pt) in every cell, row by row (fixed Δt, tol from loose to tight).
# max_rank bounds the memory of each cell: a cell that reaches it is recorded as :max_rank, and the tighter tolerances of its row are skipped.
# The record is written to ./spin_boson/run.jld2 after every cell; save_pts = true also keeps every process tensor in ./spin_boson/pts/.
conv = convergence_run(sz, σx, delta_ts, bcf, tols; name="spin_boson", model, value_name="sz", save_pts=true, max_rank=130)
println(conv)

# If the run is interrupted (Ctrl-C, a job killed on a cluster), the same call continues it where it stopped. It first
# recomputes the cheapest finished cell and compares it with the record, which catches a changed bcf or observable.

# A second observable on the same grid, from the saved process tensors: uniTEMPO is not called, and the model arguments are not needed.
# (Without saved process tensors, repeat the full call above with a new value_name: the process tensors are then recomputed.)
function sx(pt)
    ρ_t = evolve(pt, ρ_0, round(Int, last(t_eval) / pt.delta_t); h_s=σz)
    stride = round(Int, step(t_eval) / pt.delta_t)
    return [real(tr(σx * ρ)) for ρ in ρ_t[1:stride:end]]
end
conv = convergence_run(sx, conv; value_name="sx")

# A run can be loaded later, without the functions
conv = load_convergence_run("spin_boson")
conv.status    # :done, :max_rank, :no_nc or :skipped for each (Δt, tol)
conv.bond_dims # bond dimension χ of each process tensor
conv.runtimes  # seconds spent in uniTEMPO

# ⟨σz⟩(t) for every finished cell: converged cells lie on top of each other
plt = plot(xlabel="t", ylabel="⟨σz⟩", legend=:outerright)
for j in eachindex(conv.delta_ts), k in eachindex(conv.tols)
    conv.status[j, k] == :done || continue
    plot!(plt, t_eval, conv.values["sz"][j, k]; label="Δt = $(conv.delta_ts[j]), tol = $(conv.tols[k])")
end
display(plt)

# distance of every finished cell from the finest one (smallest Δt, and the tightest tol that finished there)
done = Tuple.(findall(==(:done), conv.status));
j_ref = maximum(first.(done));
k_ref = maximum(k for (j, k) in done if j == j_ref);
sz_ref = conv.values["sz"][j_ref, k_ref];
distance = [conv.status[j, k] == :done ? maximum(abs.(conv.values["sz"][j, k] .- sz_ref)) : NaN for j in eachindex(conv.delta_ts), k in eachindex(conv.tols)];
display(heatmap(log10.(conv.tols), conv.delta_ts, log10.(distance .+ 1e-16); xlabel="log10(tol)", ylabel="Δt", colorbar_title="log10 max |Δ⟨σz⟩|"))

# the process tensor judged converged, reused for later calculations
pt = load_pt(conv, j_ref, k_ref);
ρ_ss = steadystate(pt; h_s=σz)
