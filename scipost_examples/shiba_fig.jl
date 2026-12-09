using UniformTEMPO

s_z = [1 0; 0 -1];
s_x = [0 1; 1 0];
s_op = s_x;
h_s = s_z;

eta = 0.1;
w_c = 5;
bcf_0(t) = eta * (w_c / (1 + im * w_c * t))^2;
J(w) = eta * w * exp(-w / w_c);

dt = 0.1;
tol = 1e-7;
s_op = s_x;
pt_sb = uniTEMPO(s_op, dt, bcf_0, tol);

# compute susceptibility
w_eval = LinRange(0, 1, 1000);
chi_O = susceptibility(pt_sb, s_op, s_op, w_eval; h_s=h_s);
chi_zero = chi_O[1];

# plotting
using Plots
plot(xlabel="w")
plot!(w_eval, @. sign(w_eval) * real(chi_zero)^2 * π * J(abs.(w_eval)); ls=:solid, label="sgn(w)(χ_O(0))^2πJ(|w|)")
plot!(w_eval, imag.(chi_O); ls=:solid, label="Im[χ_O]")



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
    limits = ((0, 1), (0, 1)),
    xticks = [0, 0.25, 0.5, 0.75, 1],
    yticks = [0, 0.25, 0.5, 0.75, 1],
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

lines!(ax1, w_eval, @. sign(w_eval) * real(chi_zero)^2 * π * J(abs.(w_eval)); linewidth = 1.5, linestyle = :solid, color = my_colors[1], label = L"\mathrm{sgn}(\omega)(\chi_O(0))^2πJ(|\omega|)")
lines!(ax1, w_eval, imag.(chi_O); linewidth = 1.5, linestyle = (:dot, 0.75), color = my_colors[2], label = L"\mathrm{Im}[\chi_O]")
axislegend(ax1; framevisible = false, framewidth = 0.5, labelsize = 10, rowgap = 0, padding = (0, 0, 0, 0), nbanks=1, patchsize = (15, 10), position = :lt)
resize_to_layout!(fig)
fig
save("shiba_example.pdf", fig)