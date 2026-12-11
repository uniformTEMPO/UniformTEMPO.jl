# Linear and 2-dimensional spectra of a three-level system: ground state
# |0>, excited states |1>, |2> at the energies E_1, E_2, and dipole
# operator V. 
using UniformTEMPO
using LinearAlgebra
using SpecialFunctions

# three-level system
E_1 = 2; E_2 = 5
v_0 = [1, 0, 0]; v_1 = [0, 1, 0]; v_2 = [0, 0, 1]
h_s = E_1 * v_1 * v_1' + E_2 * v_2 * v_2'
s_op = v_1 * v_2' + v_2 * v_1'       # coupling to the bath
V = v_0 * v_1' + v_1 * v_0' + v_0 * v_2' + v_2 * v_0' # dipole
rho_0 = v_0 * v_0'

# ohmic bath, exponential cutoff w_c, inverse temperature beta
alpha = 0.005; w_c = 3.04; beta = 0.1
bcf(t) = 2 * alpha / beta^2 *
    (polygamma(1, (1 + im * t * w_c) / beta / w_c)
     + polygamma(1, (1 - im * t * w_c + beta * w_c) / beta / w_c))
dt = 0.025; tol = 1e-7
pt = uniTEMPO(s_op, dt, bcf, tol)

# linear spectrum
w = LinRange(-1, 8, 2000)
C_2 = two_point_correlations_fourier(pt, rho_0, V, V, w; h_s=h_s)

# 2-dimensional spectrum at zero waiting time, for the pathway with
# all four operators acting from the left. 
w_12 = LinRange(0, 7, 256)
w_34 = LinRange(0, 7.5, 256)
C_4 = four_point_correlations_fourier(pt, rho_0, V, V, V, V,
                                      w_12, 0, w_34; h_s=h_s)

using Plots
plot(w, real.(C_2); xlabel="w", label="Re C_2")
savefig("linear_spectrum.pdf")

m = maximum(abs, real.(C_4))   # symmetric color range, zero in white
heatmap(w_12, w_34, real.(C_4); cmap=:seismic, clims=(-m, m),
        xlabel="w_12", ylabel="w_34", title="Re C_4")
savefig("2d_spectrum.pdf")
