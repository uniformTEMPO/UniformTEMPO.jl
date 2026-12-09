using UniformTEMPO
using OrdinaryDiffEq

s_z = [1 0; 0 -1];
s_x = [0 1; 1 0];
e_d = w_d = 1;
T = 2π / w_d;
h_s(t) = s_z + e_d * cos(t * w_d) * s_z;
s_op = s_x;

w_c = 1;
eta = 0.1;
bcf(t) = eta * (w_c / (1 + im * w_c * t))^2;

dt = T / 60;
pt = uniTEMPO(s_op, dt, bcf, 1e-7); 
ptf = floquet_process_tensor(pt, h_s, T);
x_f = steadystate(ptf, return_full=true);

rho_0 = [1 0; 0 0]; n = 1000;
rho_t = evolve(pt, rho_0, n, h_s=h_s);
rho_t_f = evolve(pt, x_f, n, h_s=h_s);

# calculate expectation values of s_z
import LinearAlgebra.tr
t_eval = (0:n) * dt
vals = [real(tr(rho * s_z)) for rho in rho_t]
vals_f = [real(tr(rho * s_z)) for rho in rho_t_f]

# plotting
using Plots
plot(xlabel="time", ylabel="⟨σ_z⟩")
plot!(t_eval, vals, label="quench")
plot!(t_eval, vals_f, label="stationary")



# nicer plotting
using CairoMakie
using LaTeXStrings

cmfont = pwd()*"/cmunrm.ttf"
my_colors = Makie.wong_colors()

fig = Figure(size = (300, 200), fontsize = 10, fonts = (;regular = cmfont))

column1 = fig[1, 1] = GridLayout()

ax1 = Axis(column1[1, 1],
    height= 120,
    width = 230,
    limits = ((0, 100), (-1, 1)),
    xticks = [0, 25, 50, 75, 100],
    ylabel = L"⟨σ_z⟩",
    xlabel = L"\text{time }\Omega t",
    yticksize = 2,
    xticksize = 2,
    xlabelfont = :regular,
    ylabelfont = :regular,
    spinewidth = 0.5,
    xtickwidth = 0.5,
    ytickwidth = 0.5,
    xgridwidth = 0.5,
    ygridwidth = 0.5)

lines!(ax1, t_eval, vals, linewidth = 1.5, linestyle = :solid, color = my_colors[1], label = "quench")
lines!(ax1, t_eval, vals_f, linewidth = 1.5, linestyle = (:dot, 0.75), color = my_colors[2], label = "stationary")
axislegend(ax1, framevisible = false, framewidth = 0.5, labelsize = 10, rowgap = 0, padding = (0, 0, 0, 0), nbanks=1, patchsize = (15, 10))
resize_to_layout!(fig)
fig
save("floquet_dynamics_example.pdf", fig)