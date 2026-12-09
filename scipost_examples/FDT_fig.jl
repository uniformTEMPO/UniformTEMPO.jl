using UniformTEMPO

s_z = [1 0; 0 -1];
s_x = [0 1; 1 0];
s_op = s_x;
h_s = s_z;

eta = 0.1;
w_c = 5;
beta = 1;
bcf_0(t) = eta * (w_c / (1 + im * w_c * t))^2;

import SpecialFunctions.zeta, SpecialFunctions.gamma
bcf_th(t) = 2 * eta / beta^2 * real(zeta(2, (1 + beta * w_c + im * w_c * t) / (beta * w_c)));
bcf(t) = bcf_0(t) + bcf_th(t);

dt = 0.1;
tol = 1e-7;
s_op = s_x;
pt_sb = uniTEMPO(s_op, dt, bcf, tol);

# compute correlation functions
w_eval = LinRange(-5, 5, 1000);
S_O = 2 * real.(two_point_correlations_fourier(pt_sb, s_op, s_op, w_eval; h_s=h_s));
chi_O = susceptibility(pt_sb, s_op, s_op, w_eval; h_s=h_s);

# plotting
using Plots
n_B(w) = 1 / (exp(beta * w) - 1)
plot(xlabel="w")
plot!(w_eval, 2 * (n_B.(w_eval) .+ 1) .* imag.(chi_O), ls=:solid, label="2(1+n_B)Im[χ_O]")
plot!(w_eval, S_O, ls=:dash, label="S_O")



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
    limits = ((-5, 5), (0, 3)),
    xticks = [-5, -2.5, 0, 2.5, 5],
    xlabel = L"\text{frequency }\omega/\Omega",
    yticksize = 2,
    xticksize = 2,
    xlabelfont = :regular,
    ylabelfont = :regular,
    spinewidth = 0.5,
    xtickwidth = 0.5,
    ytickwidth = 0.5,
    xgridwidth = 0.5,
    ygridwidth = 0.5)

lines!(ax1, w_eval, 2 * (n_B.(w_eval) .+ 1) .* imag.(chi_O), linewidth = 1.5, linestyle = :solid, color = my_colors[1], label = L"2(1+n_B)\mathrm{Im}[χ_O]")
lines!(ax1, w_eval, S_O, linewidth = 1.5, linestyle = (:dot, 0.75), color = my_colors[2], label = L"S_O")
axislegend(ax1, framevisible = false, framewidth = 0.5, labelsize = 10, rowgap = 0, padding = (0, 0, 0, 0), nbanks=1, patchsize = (15, 10), position = :lt)
resize_to_layout!(fig)
fig
save("FDT_example.pdf", fig)