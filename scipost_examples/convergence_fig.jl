using UniformTEMPO

σ_x = [0 1; 1 0]
σ_y = [0 -im; im 0]
σ_z = [1 0; 0 -1]

ω_c = 5;
α = 0.3;
bcf(t) = α * (ω_c / (1 + im * ω_c * t))^2;

dt = 0.05;
MyPT = uniTEMPO(σ_x, dt, bcf, 1e-5);
χ = bond_dim(MyPT)

ρ_0 = [1 0; 0 0] # initial state
n = 1000 # number of time steps
ρ_t = evolve(MyPT, ρ_0, n, h_s=σ_z)

using Plots
import LinearAlgebra.tr

t_eval = (0:n) * dt
plot(xlabel="time", ylabel="⟨σ_z⟩", size=(400, 250), ylims=(-1,1))
plot!(t_eval, [real(tr(ρ * σ_z)) for ρ in ρ_t], label="$(χ)")