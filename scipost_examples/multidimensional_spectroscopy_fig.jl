# Figure of scipost_examples/multidimensional_spectroscopy.jl: linear spectrum (left) and 2-dimensional spectrum of
# the pathway with all four operators acting from the left (right), side by side, in the format of
# scipost_examples/Figure1_v01.jl (figure 2 of the paper).
using UniformTEMPO
using LinearAlgebra
using SpecialFunctions
using CairoMakie

# ─── Model and spectra: same lines as the example ───────────────────────────
E_1 = 2; E_2 = 5
v_0 = [1, 0, 0]; v_1 = [0, 1, 0]; v_2 = [0, 0, 1]
h_s = E_1 * v_1 * v_1' + E_2 * v_2 * v_2'
s_op = v_1 * v_2' + v_2 * v_1'       # coupling to the bath
V = v_0 * v_1' + v_1 * v_0' + v_0 * v_2' + v_2 * v_0' # dipole
rho_0 = v_0 * v_0'

alpha = 0.005; w_c = 3.04; beta = 0.1
bcf(t) = 2 * alpha / beta^2 *
    (polygamma(1, (1 + im * t * w_c) / beta / w_c)
     + polygamma(1, (1 - im * t * w_c + beta * w_c) / beta / w_c))
dt = 0.025; tol = 1e-7
pt = uniTEMPO(s_op, dt, bcf, tol)

w = LinRange(-1, 8, 2000)
C_2 = two_point_correlations_fourier(pt, rho_0, V, V, w; h_s=h_s)

w_12 = LinRange(0, 7, 256)
w_34 = LinRange(0, 7.5, 256)
C_4 = four_point_correlations_fourier(pt, rho_0, V, V, V, V,
                                      w_12, 0, w_34; h_s=h_s)

# ─── Figure, format of Figure1_v01.jl ───────────────────────────────────────
# colormap of the paper: :balance with the negative half compressed
function neg_compress(x; γ = 0.3)
    if x < 0.5
        return 0.5 * (x / 0.5)^γ
    else
        return x
    end
end
cm = cgrad(:balance, scale = x -> neg_compress(x; γ = 0.2))
vmax = maximum(abs, real.(C_4))  # symmetric color range, zero at the center

h = 230                          # common height of the two panels
fig = Figure()

ax1 = Axis(fig[1, 1], width = 300, height = h,
    xlabel = L"\omega", xlabelsize = 30, xticklabelsize = 15, yticklabelsize = 15)
# same units on both axes of the heatmap, as DataAspect in the paper figure
width_2 = h * (last(w_12) - first(w_12)) / (last(w_34) - first(w_34))
ax2 = Axis(fig[1, 2], width = width_2, height = h,
    xlabel = L"\omega_{12}", xlabelsize = 30, xticklabelsize = 15,
    ylabel = L"\omega_{34}", ylabelsize = 30, yticklabelsize = 15)

lines!(ax1, w, real.(C_2))
xlims!(ax1, first(w), last(w))
# Makie takes Z[i, j] at (x[i], y[j]): the rows of C_4 are w_34, so it is transposed
hm = heatmap!(ax2, w_12, w_34, transpose(real.(C_4)), colormap = cm, colorrange = (-vmax, vmax), interpolate = false)
Colorbar(fig[1, 3], hm, size = 8, ticklabelsize = 12, height = h, tellheight = false)

# column labels, as the row labels of the paper figure
Label(fig[0, 1], L"\text{Re} \{\tilde{C_2}(\omega)\}", fontsize = 22)
Label(fig[0, 2], L"\text{Re} \{\tilde{C_4}(\omega)\}", fontsize = 22)
rowgap!(fig.layout, 0, 4)
colgap!(fig.layout, 1, 30)
colgap!(fig.layout, 2, 8)
resize_to_layout!(fig)
fig
save("multidimensional_spectroscopy_example.pdf", fig)
