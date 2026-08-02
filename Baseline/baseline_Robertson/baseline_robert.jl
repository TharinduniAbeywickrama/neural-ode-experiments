println("Robertson baseline script has started.")
flush(stdout)

println("Loading Julia packages...")
flush(stdout)

###############################################################
# Baseline Neural ODE for Robertson / ROBER System
#
# Model 1:
#   dy/dt = NN(y)
#
# This is the BASELINE only.
#m
# Optimizer:
#   ADAMW with a single fixed learning rate:
#   LEARNING_RATE = 0.01
#
# Whole-dataset version:
#   - No extrapolation split
#   - No seed robustness wrapper
#   - Trains on the full time range
#   - Evaluates on the full time range
#   - No early stopping; always runs all requested epochs
#   - Records the first performance-plateau epoch
#
# Folder structure:
#
# results/baseline_seed_1234/
#   ├── data/
#   ├── model_artifacts/
#   ├── training_dynamics/
#   ├── trajectory_accuracy/
#   ├── numerical_stability/
#   ├── jacobian_diagnostics/
#   ├── physical_validity/
#   └── interactive_3d/
#
# Checks:
#   1. Training dynamics
#   2. Trajectory accuracy
#   3. Numerical stability logging
#   4. Jacobian eigenvalue diagnostics
#   5. Robertson physical validity checks
#   6. Static plots
#   7. Interactive 3D HTML plots
###############################################################

using DiffEqFlux
using OrdinaryDiffEq
using Flux
using PyPlot
using ForwardDiff
using LinearAlgebra
using Random
using Statistics
using Printf
using BSON: @save
using Flux.Optimise: update!
using Flux.Losses: mae
using DataFrames
using CSV

println("All Julia packages loaded successfully.")
flush(stdout)

###############################################################
# 0. Global settings
###############################################################

const GLOBAL_SEED = 1234
const LEARNING_RATE = 0.005

Random.seed!(GLOBAL_SEED)

const COLORS = Dict(
    "blue"   => "#1f77b4",
    "orange" => "#ff7f0e",
    "green"  => "#2ca02c",
    "purple" => "#9467bd",
    "red"    => "#d62728"
)

###############################################################
# 1. Utility functions
###############################################################

function ensure_dir(path::String)
    isdir(path) || mkpath(path)
end

function make_output_dirs(base_dir::String)
    dirs = Dict(
        "base" => base_dir,
        "data" => joinpath(base_dir, "data"),
        "model_artifacts" => joinpath(base_dir, "model_artifacts"),
        "training_dynamics" => joinpath(base_dir, "training_dynamics"),
        "trajectory_accuracy" => joinpath(base_dir, "trajectory_accuracy"),
        "numerical_stability" => joinpath(base_dir, "numerical_stability"),
        "jacobian_diagnostics" => joinpath(base_dir, "jacobian_diagnostics"),
        "physical_validity" => joinpath(base_dir, "physical_validity"),
        "phase_space_analysis" => joinpath(base_dir, "phase_space_analysis"),
        "interactive_3d" => joinpath(base_dir, "interactive_3d")
    )

    for (_, d) in dirs
        ensure_dir(d)
    end

    return dirs
end

function trapz_irregular(t, y)
    s = zero(eltype(y))
    for i in 1:length(t)-1
        dt = t[i+1] - t[i]
        s += 0.5 * dt * (y[i] + y[i+1])
    end
    return s
end

function finite_or_zero_vector(v)
    return map(x -> isfinite(x) ? x : 0.0, v)
end

function get_nfe(sol)
    return sol.destats.nf
end

function get_step_count(sol)
    ds = sol.destats
    nacc = hasproperty(ds, :naccept) ? getproperty(ds, :naccept) : 0
    nrej = hasproperty(ds, :nreject) ? getproperty(ds, :nreject) : 0
    return nacc + nrej
end

function get_accept_count(sol)
    ds = sol.destats
    return hasproperty(ds, :naccept) ? getproperty(ds, :naccept) : missing
end

function get_reject_count(sol)
    ds = sol.destats
    return hasproperty(ds, :nreject) ? getproperty(ds, :nreject) : missing
end

function safe_mean(x)
    vals = collect(skipmissing(x))
    vals = vals[isfinite.(vals)]
    isempty(vals) ? NaN : mean(vals)
end

function safe_maximum(x)
    vals = collect(skipmissing(x))
    vals = vals[isfinite.(vals)]
    isempty(vals) ? NaN : maximum(vals)
end

function safe_minimum(x)
    vals = collect(skipmissing(x))
    vals = vals[isfinite.(vals)]
    isempty(vals) ? NaN : minimum(vals)
end

function jsvec(v)
    vals = String[]
    for x in v
        if isfinite(x)
            push!(vals, @sprintf("%.17g", x))
        else
            push!(vals, "null")
        end
    end
    return "[" * join(vals, ",") * "]"
end

###############################################################
# 2. True ROBER / Robertson system
###############################################################

function rober!(du, u, k, t)
    y1, y2, y3 = u

    k1, k2, k3 = k

    du[1] = -k1 * y1 + k3 * y2 * y3
    du[2] =  k1 * y1 - k3 * y2 * y3 - k2 * y2^2
    du[3] =  k2 * y2^2

    return nothing
end

###############################################################
# 3. Metrics
###############################################################

function mse_metric(pred, truth)
    return mean((pred .- truth).^2)
end

function mae_metric(pred, truth)
    return mean(abs.(pred .- truth))
end

function relative_error(pred, truth)
    return norm(pred .- truth) / (norm(truth) + 1e-12)
end

function per_state_mse(pred, truth)
    return [mean((pred[i, :] .- truth[i, :]).^2) for i in 1:size(truth, 1)]
end

function per_state_mae(pred, truth)
    return [mean(abs.(pred[i, :] .- truth[i, :])) for i in 1:size(truth, 1)]
end

function positivity_violation(pred)
    return sum(max.(0.0, .-pred))
end

function negativity_count(pred)
    return count(x -> x < 0.0, pred)
end

function mass_error(pred)
    masses = vec(sum(pred, dims=1))
    return abs.(masses .- 1.0)
end

function final_state_error(pred, truth)
    return norm(pred[:, end] .- truth[:, end])
end

function steady_state_error(pred)
    ystar = [0.0, 0.0, 1.0]
    return norm(pred[:, end] .- ystar)
end

function divergence_flag(pred; threshold=1e6)
    if any(!isfinite, pred)
        return true
    end

    if maximum(abs.(pred)) > threshold
        return true
    end

    return false
end

###############################################################
# 4. Static plot helpers
###############################################################

function save_prediction_plot(tsteps, truth, pred, filepath; title_text="Prediction vs Truth")
    labels = ["y1", "y2", "y3"]

    fig, axs = subplots(3, 1, figsize=(9, 10))

    for i in 1:3
        ax = axs[i]

        ax.plot(
            tsteps,
            truth[i, :],
            label="Truth",
            linewidth=2.2,
            color=COLORS["blue"]
        )

        ax.plot(
            tsteps,
            pred[i, :],
            label="Baseline prediction",
            linewidth=2.0,
            linestyle="--",
            color=COLORS["orange"]
        )

        ax.set_xscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel(labels[i])
        ax.grid(true, alpha=0.3)

        if i == 1
            ax.set_title(title_text)
            ax.legend(loc="best")
        end
    end

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_loss_grad_plot(epoch, total_loss, data_loss, full_data_loss, grad_norm, filepath)
    fig, axs = subplots(1, 3, figsize=(15, 4))

    axs[1].plot(epoch, total_loss, linewidth=2.0, label="Batch total loss", color=COLORS["blue"])
    axs[1].plot(epoch, data_loss, linewidth=2.0, label="Batch data loss", color=COLORS["orange"])
    axs[1].plot(epoch, full_data_loss, linewidth=2.0, label="Full data loss", color=COLORS["green"])
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Loss")
    axs[1].set_title("Training loss dynamics")
    axs[1].grid(true, alpha=0.3)
    axs[1].legend(loc="best")

    axs[2].plot(epoch, grad_norm, linewidth=2.0, color=COLORS["purple"])
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Epoch")
    axs[2].set_ylabel("Gradient norm")
    axs[2].set_title("Gradient norm")
    axs[2].grid(true, alpha=0.3)

    axs[3].plot(epoch, full_data_loss, linewidth=2.0, color=COLORS["red"])
    axs[3].set_yscale("log")
    axs[3].set_xlabel("Epoch")
    axs[3].set_ylabel("Full data loss")
    axs[3].set_title("Convergence on whole trajectory")
    axs[3].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_error_plot(tsteps, truth, pred, filepath)
    labels = ["y1", "y2", "y3"]
    err = abs.(pred .- truth)

    fig, axs = subplots(3, 1, figsize=(9, 10))

    plot_colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]

    for i in 1:3
        ax = axs[i]

        ax.plot(
            tsteps,
            err[i, :],
            label="Absolute error $(labels[i])",
            linewidth=2.0,
            color=plot_colors[i]
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel("Absolute error")
        ax.grid(true, alpha=0.3)

        if i == 1
            ax.set_title("Prediction error over time")
            ax.legend(loc="best")
        end
    end

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_relative_error_plot(tsteps, truth, pred, filepath)
    labels = ["y1", "y2", "y3"]
    rel_err = abs.(pred .- truth) ./ (abs.(truth) .+ 1e-12)

    fig, axs = subplots(3, 1, figsize=(9, 10))
    plot_colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]

    for i in 1:3
        ax = axs[i]

        ax.plot(
            tsteps,
            rel_err[i, :],
            label="Relative error $(labels[i])",
            linewidth=2.0,
            color=plot_colors[i]
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel("Relative error")
        ax.grid(true, alpha=0.3)

        if i == 1
            ax.set_title("Relative prediction error over time")
            ax.legend(loc="best")
        end
    end

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_numerical_stability_plot(epoch, full_nfe, full_steps, filepath)
    fig, axs = subplots(1, 2, figsize=(12, 4))

    axs[1].plot(epoch, full_nfe, linewidth=2.0, color=COLORS["blue"])
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("NFE")
    axs[1].set_title("Forward solver NFE")
    axs[1].grid(true, alpha=0.3)

    axs[2].plot(epoch, full_steps, linewidth=2.0, color=COLORS["orange"])
    axs[2].set_xlabel("Epoch")
    axs[2].set_ylabel("Solver step count")
    axs[2].set_title("Solver step count")
    axs[2].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_accept_reject_plot(epoch, naccept, nreject, filepath)
    fig, ax = subplots(figsize=(8, 5))

    ax.plot(epoch, naccept, linewidth=2.0, label="Accepted steps", color=COLORS["green"])
    ax.plot(epoch, nreject, linewidth=2.0, label="Rejected steps", color=COLORS["red"])

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Step count")
    ax.set_title("Accepted and rejected solver steps")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_physical_validity_plot(tsteps, pred, filepath)
    m_err = mass_error(pred)
    neg = vec(sum(max.(0.0, .-pred), dims=1))

    fig, axs = subplots(1, 2, figsize=(13, 4))

    axs[1].plot(tsteps, m_err, linewidth=2.0, color=COLORS["green"])
    axs[1].axvspan(tsteps[1], tsteps[min(5, length(tsteps))], color=COLORS["purple"], alpha=0.12)
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Time")
    axs[1].set_ylabel("|y1 + y2 + y3 - 1|")
    axs[1].set_title("Mass conservation error")
    axs[1].grid(true, alpha=0.3)

    axs[2].plot(tsteps, neg, linewidth=2.0, color=COLORS["red"])
    axs[2].set_xscale("log")
    axs[2].set_yscale("symlog", linthresh=1e-16)
    axs[2].set_xlabel("Time")
    axs[2].set_ylabel("Total negativity")
    axs[2].set_title("Positivity violation")
    axs[2].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_state_sum_plot(tsteps, pred, filepath)
    masses = vec(sum(pred, dims=1))

    fig, ax = subplots(figsize=(8, 5))

    ax.plot(tsteps, masses, linewidth=2.0, color=COLORS["blue"], label="Predicted y1+y2+y3")
    ax.axhline(1.0, color=COLORS["red"], linestyle=":", linewidth=2.0, label="Ideal mass = 1")

    ax.set_xscale("log")
    ax.set_xlabel("Time")
    ax.set_ylabel("State sum")
    ax.set_title("Predicted mass conservation")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_phase_portrait_with_circle(tsteps, truth, pred, filepath)
    fig, ax = subplots(figsize=(7, 6))

    ax.plot(
        truth[1, :],
        truth[3, :],
        linewidth=2.2,
        label="Truth phase path",
        color=COLORS["blue"]
    )

    ax.plot(
        pred[1, :],
        pred[3, :],
        linewidth=2.0,
        linestyle="--",
        label="Baseline prediction phase path",
        color=COLORS["orange"]
    )

    idx = min(8, size(truth, 2))
    cx = truth[1, idx]
    cy = truth[3, idx]

    θ = range(0, 2π, length=200)
    radius = 0.07
    circle_x = cx .+ radius .* cos.(θ)
    circle_y = cy .+ radius .* sin.(θ)

    ax.plot(
        circle_x,
        circle_y,
        color=COLORS["purple"],
        linewidth=2.5,
        linestyle="--",
        label="Highlighted transient"
    )

    ax.annotate(
        "early stiff transient",
        xy=(cx, cy),
        xytext=(cx - 0.25, cy + 0.18),
        arrowprops=Dict("arrowstyle" => "->", "color" => COLORS["purple"]),
        color=COLORS["purple"]
    )

    ax.set_xlabel("y1")
    ax.set_ylabel("y3")
    ax.set_title("Phase portrait with highlighted transient region")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_phase_space_error_plot(tsteps, phase_error_values, filepath)
    fig, ax = subplots(figsize=(8, 5))

    ax.plot(
        tsteps,
        phase_error_values,
        linewidth=2.0,
        color=COLORS["red"]
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time")
    ax.set_ylabel("Euclidean state-space error")
    ax.set_title("Robertson phase-space error")
    ax.grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_jacobian_diagnostics_plot(tsteps, max_real_eigs, spectral_radii, filepath)
    fig, axs = subplots(1, 2, figsize=(13, 4))

    axs[1].plot(tsteps, max_real_eigs, linewidth=2.0, color=COLORS["purple"])
    axs[1].axhline(0.0, color=COLORS["red"], linestyle=":", linewidth=2.0)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Time")
    axs[1].set_ylabel("max Re(λ(J))")
    axs[1].set_title("Jacobian maximum real eigenvalue")
    axs[1].grid(true, alpha=0.3)

    axs[2].plot(tsteps, spectral_radii, linewidth=2.0, color=COLORS["green"])
    axs[2].set_xscale("log")
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Time")
    axs[2].set_ylabel("Spectral radius ρ(J)")
    axs[2].set_title("Jacobian spectral radius")
    axs[2].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_jacobian_histogram(max_real_eigs, filepath)
    vals = max_real_eigs[isfinite.(max_real_eigs)]

    fig, ax = subplots(figsize=(8, 5))

    ax.hist(vals, bins=30, color=COLORS["purple"], alpha=0.75)
    ax.axvline(0.0, color=COLORS["red"], linestyle=":", linewidth=2.0, label="zero")

    ax.set_xlabel("max Re(λ(J))")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Jacobian maximum real eigenvalues")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

###############################################################
# 5. Interactive 3D HTML plots
###############################################################

function save_interactive_3d_trajectory_html(tsteps, truth, pred, filepath)
    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script>
<title>Interactive 3D Robertson Trajectory</title>
</head>
<body>
<div id="plot" style="width:100%;height:850px;"></div>
<script>
const truthTrace = {
    x: $(jsvec(truth[1, :])),
    y: $(jsvec(truth[2, :])),
    z: $(jsvec(truth[3, :])),
    mode: "lines",
    type: "scatter3d",
    name: "Truth",
    line: {color: "$(COLORS["blue"])", width: 6}
};

const predTrace = {
    x: $(jsvec(pred[1, :])),
    y: $(jsvec(pred[2, :])),
    z: $(jsvec(pred[3, :])),
    mode: "lines",
    type: "scatter3d",
    name: "Baseline prediction",
    line: {color: "$(COLORS["orange"])", width: 5}
};

const layout = {
    title: "Interactive 3D Robertson trajectory: y1-y2-y3",
    scene: {
        xaxis: {title: "y1"},
        yaxis: {title: "y2"},
        zaxis: {title: "y3"}
    },
    legend: {x: 0.02, y: 0.98},
    margin: {l: 0, r: 0, b: 0, t: 50}
};

Plotly.newPlot("plot", [truthTrace, predTrace], layout);
</script>
</body>
</html>
"""

    open(filepath, "w") do io
        write(io, html)
    end
end

function save_interactive_3d_error_surface_html(tsteps, truth, pred, filepath)
    err = abs.(pred .- truth)
    logt = log10.(tsteps)

    zrows = String[]
    for i in 1:3
        push!(zrows, jsvec(err[i, :]))
    end
    zstr = "[" * join(zrows, ",") * "]"

    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script>
<title>Interactive 3D Error Surface</title>
</head>
<body>
<div id="plot" style="width:100%;height:850px;"></div>
<script>
const surfaceTrace = {
    x: $(jsvec(logt)),
    y: [1, 2, 3],
    z: $zstr,
    type: "surface",
    colorscale: "Viridis",
    name: "Absolute error"
};

const layout = {
    title: "Interactive 3D error surface: state error over log-time",
    scene: {
        xaxis: {title: "log10(time)"},
        yaxis: {title: "State index: 1=y1, 2=y2, 3=y3"},
        zaxis: {title: "Absolute error"}
    },
    margin: {l: 0, r: 0, b: 0, t: 50}
};

Plotly.newPlot("plot", [surfaceTrace], layout);
</script>
</body>
</html>
"""

    open(filepath, "w") do io
        write(io, html)
    end
end

function save_interactive_3d_jacobian_html(tsteps, max_real_eigs, spectral_radii, filepath)
    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script>
<title>Interactive Jacobian Stability Diagnostic</title>
</head>
<body>
<div id="plot" style="width:100%;height:850px;"></div>
<script>
const trace = {
    x: $(jsvec(log10.(tsteps))),
    y: $(jsvec(max_real_eigs)),
    z: $(jsvec(spectral_radii)),
    mode: "lines+markers",
    type: "scatter3d",
    name: "Jacobian diagnostics",
    line: {color: "$(COLORS["purple"])", width: 5},
    marker: {size: 3, color: "$(COLORS["green"])"}
};

const layout = {
    title: "Interactive Jacobian diagnostic: max Re eigenvalue vs spectral radius",
    scene: {
        xaxis: {title: "log10(time)"},
        yaxis: {title: "max Re(λ(J))"},
        zaxis: {title: "Spectral radius ρ(J)"}
    },
    margin: {l: 0, r: 0, b: 0, t: 50}
};

Plotly.newPlot("plot", [trace], layout);
</script>
</body>
</html>
"""

    open(filepath, "w") do io
        write(io, html)
    end
end

###############################################################
# 6. Build and train one baseline experiment
###############################################################

function make_baseline_experiment(;
    seed=GLOBAL_SEED,
    run_name="baseline_seed_1234",
    n_epoch=50000,
    ntotal=50,
    batch_size=50,
    n_plot=200,
    patience=500,
    min_delta=1e-8,
    warmup_epochs=500,
    stop_metric=:full_data_loss
)
    Random.seed!(seed)

    dir = @__DIR__
    base_dir = joinpath(dir, "results", run_name)
    dirs = make_output_dirs(base_dir)

    println("===================================================")
    println("Running baseline Neural ODE on the whole dataset")
    println("Seed: $seed")
    println("Run name: $run_name")
    println("Epochs: $n_epoch")
    println("Learning rate: $LEARNING_RATE")
    println("Early stopping: disabled")
    println("Performance plateau will be detected and recorded, but training will continue")
    println("===================================================")
    println("Output directory:")
    println(base_dir)

    ###########################################################
    # Settings
    ###########################################################

    lb = 1e-6
    reltol = 1e-6

    u0 = Float64[1.0, 0.0, 0.0]
    k  = Float64[0.04, 3e7, 1e4]

    tspan = (0.0, 1e5)
    t_end = tspan[2]

    tsteps = collect(10 .^ range(-5, log10(tspan[2]), length=ntotal))

    batch_size = min(batch_size, ntotal)

    opt = ADAMW(LEARNING_RATE, (0.9, 0.999), 1e-6)
    ode_solver = AutoTsit5(Rosenbrock23(autodiff=false))

    ###########################################################
    # True ROBER trajectory
    ###########################################################

    prob_rober = ODEProblem(rober!, u0, tspan, k)

    sol_rober = solve(
        prob_rober,
        ode_solver;
        saveat=tsteps,
        abstol=1e-10,
        reltol=1e-10
    )

    if sol_rober.retcode != ReturnCode.Success
        error("True Robertson solve failed with retcode $(sol_rober.retcode)")
    end

    normdata = Array(sol_rober)

    yscale = maximum(normdata, dims=2)
    yscale_ = vec(yscale[:, 1])

    CSV.write(
        joinpath(dirs["data"], "true_robertson_data.csv"),
        DataFrame(
            time=tsteps,
            y1=normdata[1, :],
            y2=normdata[2, :],
            y3=normdata[3, :]
        )
    )

    ###########################################################
    # Neural ODE model
    ###########################################################

    i_slow = [1, 2, 3]
    nslow = length(i_slow)
    node = 5

    dudt2 = Chain(
        Dense(nslow, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, nslow)
    )

    dudt2 = Flux.f64(dudt2)

    p, re = Flux.destructure(dudt2)

    function rhs(u, p)
        nn = re(p)
        return nn(u) .* yscale_ ./ t_end
    end

    function dudt!(du, u, p, t)
        du .= rhs(u, p)
        return nothing
    end

    prob = ODEProblem(dudt!, u0[i_slow], tspan)

    ###########################################################
    # Solve model trajectory
    ###########################################################

    function solve_pred(p, sample::Int)
        sample = min(sample, ntotal)
        ts = tsteps[1:sample]

        _prob = remake(prob, p=p, tspan=(0.0, ts[end]))

        sol = solve(
            _prob,
            ode_solver;
            saveat=ts,
            abstol=lb,
            reltol=reltol
        )

        if sol.retcode != ReturnCode.Success
            pred = fill(NaN, nslow, sample)
        else
            pred = Array(sol)
        end

        nfe = get_nfe(sol)
        step_count = get_step_count(sol)
        naccept = get_accept_count(sol)
        nreject = get_reject_count(sol)

        return pred, sol.retcode, nfe, step_count, naccept, nreject
    end

    ###########################################################
    # Baseline diagnostic terms
    ###########################################################
    # These are NOT added to the loss.
    # They are only logged to understand baseline behaviour.
    ###########################################################

    function diagnostic_terms(p, pred, ts)
        kinetic_vals = zeros(Float64, length(ts))
        jac_vals = zeros(Float64, length(ts))
        max_real_eig_vals = zeros(Float64, length(ts))
        spectral_radius_vals = zeros(Float64, length(ts))

        p_val = ForwardDiff.value.(p)

        for i in eachindex(ts)
            u = ForwardDiff.value.(pred[:, i])

            if any(!isfinite, u)
                kinetic_vals[i] = NaN
                jac_vals[i] = NaN
                max_real_eig_vals[i] = NaN
                spectral_radius_vals[i] = NaN
                continue
            end

            fu = rhs(u, p_val)
            kinetic_vals[i] = sum(abs2, fu)

            Ju = ForwardDiff.jacobian(x -> rhs(x, p_val), u)
            jac_vals[i] = sum(abs2, Ju)

            ev = eigvals(Ju)
            max_real_eig_vals[i] = maximum(real.(ev))
            spectral_radius_vals[i] = maximum(abs.(ev))
        end

        kinetic_reg = trapz_irregular(ts, finite_or_zero_vector(kinetic_vals)) / ts[end]
        jac_reg = trapz_irregular(ts, finite_or_zero_vector(jac_vals)) / ts[end]

        return kinetic_reg, jac_reg, max_real_eig_vals, spectral_radius_vals
    end

    ###########################################################
    # Loss
    ###########################################################

    function loss_parts(p, sample::Int=ntotal)
        sample = min(sample, ntotal)

        pred, retcode, nfe, step_count, naccept, nreject = solve_pred(p, sample)
        ts = tsteps[1:sample]

        if retcode != ReturnCode.Success || any(!isfinite, pred)
            return Inf, Inf, NaN, NaN, nfe, step_count, naccept, nreject, pred
        end

        data_loss = mae(
            pred ./ yscale,
            normdata[i_slow, 1:size(pred, 2)] ./ yscale
        )

        kinetic_reg, jac_reg, _, _ = diagnostic_terms(p, pred, ts)

        total_loss = data_loss

        return total_loss, data_loss, kinetic_reg, jac_reg, nfe, step_count, naccept, nreject, pred
    end

    ###########################################################
    # Evaluation on full trajectory
    ###########################################################

    function eval_full(p)
        pred, retcode, nfe, step_count, naccept, nreject = solve_pred(p, ntotal)

        truth = normdata[i_slow, :]

        if retcode != ReturnCode.Success || any(!isfinite, pred)
            abs_err = fill(NaN, size(truth))
            rel_err = fill(NaN, size(truth))

            return Dict(
                "pred" => pred,
                "truth" => truth,
                "retcode" => string(retcode),
                "total_loss" => Inf,
                "data_loss" => Inf,
                "kinetic_reg" => NaN,
                "jac_reg" => NaN,
                "nfe" => nfe,
                "step_count" => step_count,
                "naccept" => naccept,
                "nreject" => nreject,
                "mae_full" => NaN,
                "mse_full" => NaN,
                "rel_full" => NaN,
                "abs_err" => abs_err,
                "rel_err" => rel_err,
                "mass_error" => fill(NaN, ntotal),
                "mean_mass_error" => NaN,
                "max_mass_error" => NaN,
                "positivity_violation" => NaN,
                "negativity_count" => 0,
                "final_state_error" => NaN,
                "steady_state_error" => NaN,
                "diverged" => true,
                "max_real_eigs" => fill(NaN, ntotal),
                "spectral_radii" => fill(NaN, ntotal),
                "mean_max_real_eig" => NaN,
                "max_max_real_eig" => NaN,
                "mean_spectral_radius" => NaN,
                "max_spectral_radius" => NaN
            )
        end

        abs_err = abs.(pred .- truth)
        rel_err = abs_err ./ (abs.(truth) .+ 1e-12)

        mae_full = mae_metric(pred, truth)
        mse_full = mse_metric(pred, truth)
        rel_full = relative_error(pred, truth)

        kinetic_reg, jac_reg, max_real_eigs, spectral_radii = diagnostic_terms(p, pred, tsteps)

        m_err = mass_error(pred)

        return Dict(
            "pred" => pred,
            "truth" => truth,
            "retcode" => string(retcode),
            "total_loss" => mae_full,
            "data_loss" => mae_full,
            "kinetic_reg" => kinetic_reg,
            "jac_reg" => jac_reg,
            "nfe" => nfe,
            "step_count" => step_count,
            "naccept" => naccept,
            "nreject" => nreject,
            "mae_full" => mae_full,
            "mse_full" => mse_full,
            "rel_full" => rel_full,
            "abs_err" => abs_err,
            "rel_err" => rel_err,
            "mass_error" => m_err,
            "mean_mass_error" => mean(m_err),
            "max_mass_error" => maximum(m_err),
            "positivity_violation" => positivity_violation(pred),
            "negativity_count" => negativity_count(pred),
            "final_state_error" => final_state_error(pred, truth),
            "steady_state_error" => steady_state_error(pred),
            "diverged" => divergence_flag(pred),
            "max_real_eigs" => max_real_eigs,
            "spectral_radii" => spectral_radii,
            "mean_max_real_eig" => safe_mean(max_real_eigs),
            "max_max_real_eig" => safe_maximum(max_real_eigs),
            "mean_spectral_radius" => safe_mean(spectral_radii),
            "max_spectral_radius" => safe_maximum(spectral_radii)
        )
    end

    ###########################################################
    # Logging arrays
    ###########################################################

    list_epoch          = Int[]
    list_total_loss     = Float64[]
    list_data_loss      = Float64[]
    list_kdiag          = Float64[]
    list_jdiag          = Float64[]
    list_grad           = Float64[]
    list_nfe            = Int[]
    list_steps          = Int[]
    list_naccept        = Any[]
    list_nreject        = Any[]
    list_time           = Float64[]

    list_full_data      = Float64[]
    list_full_mse       = Float64[]
    list_full_nfe       = Int[]
    list_full_steps     = Int[]
    list_full_naccept   = Any[]
    list_full_nreject   = Any[]
    list_full_jdiag     = Float64[]
    list_full_kdiag     = Float64[]
    list_full_mass_err  = Float64[]
    list_full_posviol   = Float64[]
    list_full_maxeig    = Float64[]

    ###########################################################
    # Best-model tracking and performance-plateau detection
    ###########################################################
    # Training never stops early. The first epoch at which the
    # selected metric has failed to improve for `patience`
    # consecutive epochs is recorded as the plateau epoch.
    ###########################################################

    t0 = time()

    best_metric = Inf
    best_epoch = 0
    best_time = 0.0
    best_p = copy(p)
    best_full_eval = nothing
    no_improve_count = 0

    plateau_detected = false
    plateau_epoch = 0
    plateau_time = 0.0
    plateau_best_epoch = 0
    plateau_best_metric = Inf

    early_stopped = false
    stopped_epoch = n_epoch
    stopped_time = 0.0

    ###########################################################
    # Training loop
    ###########################################################

    for epoch in 1:n_epoch
        sample = rand(max(5, batch_size):ntotal)

        total_loss, data_loss, kdiag, jdiag, nfe, step_count, naccept, nreject, pred = loss_parts(p, sample)

        grad = ForwardDiff.gradient(pp -> begin
            l, _, _, _, _, _, _, _, _ = loss_parts(pp, sample)
            l
        end, p)

        grad_norm = norm(grad, 2)

        update!(opt, p, grad)

        elapsed = time() - t0

        full_eval = eval_full(p)

        push!(list_epoch, epoch)
        push!(list_total_loss, total_loss)
        push!(list_data_loss, data_loss)
        push!(list_kdiag, kdiag)
        push!(list_jdiag, jdiag)
        push!(list_grad, grad_norm)
        push!(list_nfe, nfe)
        push!(list_steps, step_count)
        push!(list_naccept, naccept)
        push!(list_nreject, nreject)
        push!(list_time, elapsed)

        push!(list_full_data, full_eval["mae_full"])
        push!(list_full_mse, full_eval["mse_full"])
        push!(list_full_nfe, full_eval["nfe"])
        push!(list_full_steps, full_eval["step_count"])
        push!(list_full_naccept, full_eval["naccept"])
        push!(list_full_nreject, full_eval["nreject"])
        push!(list_full_jdiag, full_eval["jac_reg"])
        push!(list_full_kdiag, full_eval["kinetic_reg"])
        push!(list_full_mass_err, full_eval["max_mass_error"])
        push!(list_full_posviol, full_eval["positivity_violation"])
        push!(list_full_maxeig, full_eval["max_max_real_eig"])

        current_metric = if stop_metric == :full_data_loss
            full_eval["mae_full"]
        elseif stop_metric == :full_mse
            full_eval["mse_full"]
        else
            full_eval["mae_full"]
        end

        if current_metric < best_metric - min_delta
            best_metric = current_metric
            best_epoch = epoch
            best_time = elapsed
            best_p = copy(p)
            best_full_eval = full_eval
            no_improve_count = 0
        else
            no_improve_count += 1
        end

        if epoch % 100 == 0 || epoch == 1
            @printf(
                "[%s] seed=%d epoch=%d | batch_loss=%.4e | full_MAE=%.4e | full_MSE=%.4e | grad=%.3e | NFE=%d | steps=%d | max_mass_err=%.3e | max_ReEig=%.3e | no_improve=%d\n",
                run_name,
                seed,
                epoch,
                total_loss,
                full_eval["mae_full"],
                full_eval["mse_full"],
                grad_norm,
                full_eval["nfe"],
                full_eval["step_count"],
                full_eval["max_mass_error"],
                full_eval["max_max_real_eig"],
                no_improve_count
            )
            flush(stdout)
        end

        if epoch % n_plot == 0
            save_prediction_plot(
                tsteps,
                full_eval["truth"],
                full_eval["pred"],
                joinpath(dirs["trajectory_accuracy"], "pred_epoch_$(lpad(epoch, 6, '0')).png");
                title_text="$(run_name): prediction at epoch $epoch"
            )

            save_loss_grad_plot(
                list_epoch,
                list_total_loss,
                list_data_loss,
                list_full_data,
                list_grad,
                joinpath(dirs["training_dynamics"], "loss_grad_epoch_$(lpad(epoch, 6, '0')).png")
            )
        end

        if (
            !plateau_detected &&
            epoch >= warmup_epochs &&
            no_improve_count >= patience
        )
            plateau_detected = true
            plateau_epoch = epoch
            plateau_time = elapsed
            plateau_best_epoch = best_epoch
            plateau_best_metric = best_metric

            println(
                "[$run_name] Performance plateau detected at epoch $epoch. " *
                "Best metric so far was $(best_metric) at epoch $(best_epoch). " *
                "Training will continue to epoch $(n_epoch)."
            )
            flush(stdout)
        end
    end

    stopped_epoch = n_epoch
    stopped_time = time() - t0

    final_eval = isnothing(best_full_eval) ? eval_full(best_p) : best_full_eval

    ###########################################################
    # Extract final data
    ###########################################################

    pred = final_eval["pred"]
    truth = final_eval["truth"]
    max_real_eigs = final_eval["max_real_eigs"]
    spectral_radii = final_eval["spectral_radii"]
    m_err = final_eval["mass_error"]

    state_mse = per_state_mse(pred, truth)
    state_mae = per_state_mae(pred, truth)

    ###########################################################
    # Build logs and summary statistics
    ###########################################################

    log_df = DataFrame(
        epoch = list_epoch,
        batch_total_loss = list_total_loss,
        batch_data_loss = list_data_loss,
        batch_kinetic_diagnostic = list_kdiag,
        batch_jacobian_diagnostic = list_jdiag,
        grad_norm = list_grad,
        batch_nfe = list_nfe,
        batch_step_count = list_steps,
        batch_naccept = list_naccept,
        batch_nreject = list_nreject,
        wall_time = list_time,
        full_mae = list_full_data,
        full_mse = list_full_mse,
        full_nfe = list_full_nfe,
        full_step_count = list_full_steps,
        full_naccept = list_full_naccept,
        full_nreject = list_full_nreject,
        full_jacobian_diagnostic = list_full_jdiag,
        full_kinetic_diagnostic = list_full_kdiag,
        full_max_mass_error = list_full_mass_err,
        full_positivity_violation = list_full_posviol,
        full_max_real_eig = list_full_maxeig
    )

    phase_error_values = [
        norm(pred[:, i] .- truth[:, i])
        for i in 1:size(truth, 2)
    ]
    phase_mae = mean(phase_error_values)
    phase_rmse = sqrt(mean(phase_error_values .^ 2))

    pred_df = DataFrame(
        time = tsteps,
        true_y1 = truth[1, :],
        true_y2 = truth[2, :],
        true_y3 = truth[3, :],
        pred_y1 = pred[1, :],
        pred_y2 = pred[2, :],
        pred_y3 = pred[3, :],
        abs_err_y1 = abs.(pred[1, :] .- truth[1, :]),
        abs_err_y2 = abs.(pred[2, :] .- truth[2, :]),
        abs_err_y3 = abs.(pred[3, :] .- truth[3, :]),
        rel_err_y1 = abs.(pred[1, :] .- truth[1, :]) ./ (abs.(truth[1, :]) .+ 1e-12),
        rel_err_y2 = abs.(pred[2, :] .- truth[2, :]) ./ (abs.(truth[2, :]) .+ 1e-12),
        rel_err_y3 = abs.(pred[3, :] .- truth[3, :]) ./ (abs.(truth[3, :]) .+ 1e-12),
        phase_space_error = phase_error_values,
        mass_error = m_err,
        jacobian_max_real_eig = max_real_eigs,
        jacobian_spectral_radius = spectral_radii
    )

    metrics_df = DataFrame(
        seed = seed,
        run_name = run_name,
        model = "baseline_neural_ode",
        learning_rate = LEARNING_RATE,
        ntotal = ntotal,
        max_epoch_budget = n_epoch,
        early_stopped = false,
        stopped_epoch = stopped_epoch,
        stopped_time = stopped_time,
        plateau_detected = plateau_detected,
        plateau_epoch = plateau_epoch,
        plateau_time = plateau_time,
        plateau_best_epoch = plateau_best_epoch,
        plateau_best_metric = plateau_best_metric,
        best_epoch = best_epoch,
        best_time = best_time,
        best_metric = best_metric,
        solver_retcode = final_eval["retcode"],
        full_mae = final_eval["mae_full"],
        full_mse = final_eval["mse_full"],
        full_relative_error = final_eval["rel_full"],
        phase_mae = phase_mae,
        phase_rmse = phase_rmse,
        mse_y1 = state_mse[1],
        mse_y2 = state_mse[2],
        mse_y3 = state_mse[3],
        mae_y1 = state_mae[1],
        mae_y2 = state_mae[2],
        mae_y3 = state_mae[3],
        final_state_error = final_eval["final_state_error"],
        steady_state_error = final_eval["steady_state_error"],
        positivity_violation = final_eval["positivity_violation"],
        negativity_count = final_eval["negativity_count"],
        mean_mass_error = final_eval["mean_mass_error"],
        max_mass_error = final_eval["max_mass_error"],
        diverged = final_eval["diverged"],
        final_nfe = final_eval["nfe"],
        final_step_count = final_eval["step_count"],
        final_naccept = final_eval["naccept"],
        final_nreject = final_eval["nreject"],
        kinetic_diagnostic = final_eval["kinetic_reg"],
        jacobian_frobenius_diagnostic = final_eval["jac_reg"],
        mean_jacobian_max_real_eig = final_eval["mean_max_real_eig"],
        max_jacobian_max_real_eig = final_eval["max_max_real_eig"],
        mean_jacobian_spectral_radius = final_eval["mean_spectral_radius"],
        max_jacobian_spectral_radius = final_eval["max_spectral_radius"]
    )

    training_summary_df = DataFrame(
        seed = seed,
        learning_rate = LEARNING_RATE,
        final_batch_total_loss = last(list_total_loss),
        final_batch_data_loss = last(list_data_loss),
        final_full_mae = final_eval["mae_full"],
        final_full_mse = final_eval["mse_full"],
        min_full_mae = safe_minimum(list_full_data),
        min_full_mse = safe_minimum(list_full_mse),
        final_grad_norm = last(list_grad),
        max_grad_norm = safe_maximum(list_grad),
        min_grad_norm = safe_minimum(list_grad),
        stopped_epoch = stopped_epoch,
        stopped_time = stopped_time,
        plateau_detected = plateau_detected,
        plateau_epoch = plateau_epoch,
        plateau_time = plateau_time,
        plateau_best_epoch = plateau_best_epoch,
        plateau_best_metric = plateau_best_metric,
        best_epoch = best_epoch,
        best_metric = best_metric,
        early_stopped = false
    )

    trajectory_summary_df = DataFrame(
        seed = seed,
        full_mae = final_eval["mae_full"],
        full_mse = final_eval["mse_full"],
        full_relative_error = final_eval["rel_full"],
        mae_y1 = state_mae[1],
        mae_y2 = state_mae[2],
        mae_y3 = state_mae[3],
        mse_y1 = state_mse[1],
        mse_y2 = state_mse[2],
        mse_y3 = state_mse[3],
        final_state_error = final_eval["final_state_error"],
        steady_state_error = final_eval["steady_state_error"]
    )

    phase_summary_df = DataFrame(
        seed = seed,
        phase_mae = phase_mae,
        phase_rmse = phase_rmse,
        final_state_error = final_eval["final_state_error"],
        steady_state_error = final_eval["steady_state_error"]
    )

    numerical_summary_df = DataFrame(
        seed = seed,
        solver_retcode = final_eval["retcode"],
        final_nfe = final_eval["nfe"],
        final_step_count = final_eval["step_count"],
        final_naccept = final_eval["naccept"],
        final_nreject = final_eval["nreject"],
        mean_full_nfe_over_training = safe_mean(list_full_nfe),
        max_full_nfe_over_training = safe_maximum(list_full_nfe),
        mean_full_step_count_over_training = safe_mean(list_full_steps),
        max_full_step_count_over_training = safe_maximum(list_full_steps),
        diverged = final_eval["diverged"]
    )

    jacobian_summary_df = DataFrame(
        seed = seed,
        jacobian_frobenius_diagnostic = final_eval["jac_reg"],
        mean_jacobian_max_real_eig = final_eval["mean_max_real_eig"],
        max_jacobian_max_real_eig = final_eval["max_max_real_eig"],
        min_jacobian_max_real_eig = safe_minimum(max_real_eigs),
        mean_jacobian_spectral_radius = final_eval["mean_spectral_radius"],
        max_jacobian_spectral_radius = final_eval["max_spectral_radius"],
        min_jacobian_spectral_radius = safe_minimum(spectral_radii),
        positive_max_real_eig_count = count(x -> isfinite(x) && x > 0.0, max_real_eigs)
    )

    physical_summary_df = DataFrame(
        seed = seed,
        positivity_violation = final_eval["positivity_violation"],
        negativity_count = final_eval["negativity_count"],
        mean_mass_error = final_eval["mean_mass_error"],
        max_mass_error = final_eval["max_mass_error"],
        final_mass_error = m_err[end],
        final_state_error = final_eval["final_state_error"],
        steady_state_error = final_eval["steady_state_error"]
    )

    ###########################################################
    # Save CSVs into respective category folders
    ###########################################################

    CSV.write(joinpath(dirs["training_dynamics"], "training_log.csv"), log_df)
    CSV.write(joinpath(dirs["training_dynamics"], "training_dynamics_summary.csv"), training_summary_df)

    CSV.write(joinpath(dirs["trajectory_accuracy"], "trajectory_predictions.csv"), pred_df)
    CSV.write(joinpath(dirs["trajectory_accuracy"], "trajectory_accuracy_summary.csv"), trajectory_summary_df)

    CSV.write(
        joinpath(dirs["phase_space_analysis"], "phase_space_timeseries.csv"),
        pred_df[:, [
            :time,
            :true_y1,
            :true_y2,
            :true_y3,
            :pred_y1,
            :pred_y2,
            :pred_y3,
            :phase_space_error
        ]]
    )
    CSV.write(
        joinpath(dirs["phase_space_analysis"], "phase_space_summary.csv"),
        phase_summary_df
    )

    CSV.write(joinpath(dirs["numerical_stability"], "numerical_stability_log.csv"), log_df[:, [
        :epoch,
        :batch_nfe,
        :batch_step_count,
        :batch_naccept,
        :batch_nreject,
        :full_nfe,
        :full_step_count,
        :full_naccept,
        :full_nreject,
        :wall_time
    ]])
    CSV.write(joinpath(dirs["numerical_stability"], "numerical_stability_summary.csv"), numerical_summary_df)

    CSV.write(joinpath(dirs["jacobian_diagnostics"], "jacobian_diagnostics_timeseries.csv"), pred_df[:, [
        :time,
        :jacobian_max_real_eig,
        :jacobian_spectral_radius
    ]])
    CSV.write(joinpath(dirs["jacobian_diagnostics"], "jacobian_diagnostics_summary.csv"), jacobian_summary_df)

    CSV.write(joinpath(dirs["physical_validity"], "physical_validity_timeseries.csv"), pred_df[:, [
        :time,
        :pred_y1,
        :pred_y2,
        :pred_y3,
        :mass_error
    ]])
    CSV.write(joinpath(dirs["physical_validity"], "physical_validity_summary.csv"), physical_summary_df)

    CSV.write(joinpath(dirs["data"], "final_metrics_all.csv"), metrics_df)
    CSV.write(joinpath(dirs["data"], "final_predictions_all.csv"), pred_df)
    CSV.write(joinpath(dirs["data"], "training_log_all.csv"), log_df)

    ###########################################################
    # Save BSON result
    ###########################################################

    results = Dict(
        "seed" => seed,
        "run_name" => run_name,
        "model" => "baseline_neural_ode",
        "learning_rate" => LEARNING_RATE,
        "tsteps" => tsteps,
        "normdata" => normdata,
        "training_log" => log_df,
        "metrics" => metrics_df,
        "phase_summary" => phase_summary_df,
        "final_eval" => final_eval,
        "best_p" => best_p,
        "early_stopped" => false,
        "stopped_epoch" => stopped_epoch,
        "plateau_detected" => plateau_detected,
        "plateau_epoch" => plateau_epoch,
        "plateau_time" => plateau_time,
        "plateau_best_epoch" => plateau_best_epoch,
        "plateau_best_metric" => plateau_best_metric,
        "best_epoch" => best_epoch,
        "output_dirs" => dirs
    )

    @save joinpath(dirs["model_artifacts"], "results.bson") results

    ###########################################################
    # Save plots into respective category folders
    ###########################################################

    save_loss_grad_plot(
        list_epoch,
        list_total_loss,
        list_data_loss,
        list_full_data,
        list_grad,
        joinpath(dirs["training_dynamics"], "final_training_dynamics.png")
    )

    save_prediction_plot(
        tsteps,
        truth,
        pred,
        joinpath(dirs["trajectory_accuracy"], "final_trajectory_truth_vs_prediction.png");
        title_text="Baseline Neural ODE: Robertson whole-trajectory prediction"
    )

    save_error_plot(
        tsteps,
        truth,
        pred,
        joinpath(dirs["trajectory_accuracy"], "final_absolute_error_over_time.png")
    )

    save_relative_error_plot(
        tsteps,
        truth,
        pred,
        joinpath(dirs["trajectory_accuracy"], "final_relative_error_over_time.png")
    )

    save_phase_portrait_with_circle(
        tsteps,
        truth,
        pred,
        joinpath(dirs["trajectory_accuracy"], "final_phase_portrait_circled_transient.png")
    )

    save_phase_space_error_plot(
        tsteps,
        phase_error_values,
        joinpath(
            dirs["phase_space_analysis"],
            "final_phase_space_error.png"
        )
    )

    save_numerical_stability_plot(
        list_epoch,
        list_full_nfe,
        list_full_steps,
        joinpath(dirs["numerical_stability"], "final_numerical_stability_nfe_steps.png")
    )

    save_accept_reject_plot(
        list_epoch,
        list_full_naccept,
        list_full_nreject,
        joinpath(dirs["numerical_stability"], "final_solver_accept_reject_steps.png")
    )

    save_jacobian_diagnostics_plot(
        tsteps,
        max_real_eigs,
        spectral_radii,
        joinpath(dirs["jacobian_diagnostics"], "final_jacobian_diagnostics.png")
    )

    save_jacobian_histogram(
        max_real_eigs,
        joinpath(dirs["jacobian_diagnostics"], "final_jacobian_max_real_eig_histogram.png")
    )

    save_physical_validity_plot(
        tsteps,
        pred,
        joinpath(dirs["physical_validity"], "final_physical_validity.png")
    )

    save_state_sum_plot(
        tsteps,
        pred,
        joinpath(dirs["physical_validity"], "final_state_sum_mass_conservation.png")
    )

    ###########################################################
    # Interactive 3D plots
    ###########################################################

    save_interactive_3d_trajectory_html(
        tsteps,
        truth,
        pred,
        joinpath(dirs["interactive_3d"], "interactive_3d_trajectory.html")
    )

    save_interactive_3d_error_surface_html(
        tsteps,
        truth,
        pred,
        joinpath(dirs["interactive_3d"], "interactive_3d_error_surface.html")
    )

    save_interactive_3d_jacobian_html(
        tsteps,
        max_real_eigs,
        spectral_radii,
        joinpath(dirs["interactive_3d"], "interactive_3d_jacobian_diagnostics.html")
    )

    ###########################################################
    # Console summary
    ###########################################################

    println("\n================ FINAL BASELINE SUMMARY ================")
    println(metrics_df)
    println("=========================================================")
    println("Learning rate: $LEARNING_RATE")
    println("Best epoch: $best_epoch")
    println("Early stopping: disabled")
    println("Completed epoch: $stopped_epoch")
    println("Performance plateau detected: $plateau_detected")
    if plateau_detected
        println("First plateau epoch: $plateau_epoch")
        println("Best epoch when plateau was detected: $plateau_best_epoch")
        println("Best metric when plateau was detected: $plateau_best_metric")
    end
    println("Phase-space RMSE: $phase_rmse")
    println("Main output folder:")
    println(dirs["base"])
    println("")
    println("Training dynamics saved in:")
    println(dirs["training_dynamics"])
    println("")
    println("Trajectory accuracy saved in:")
    println(dirs["trajectory_accuracy"])
    println("")
    println("Numerical stability saved in:")
    println(dirs["numerical_stability"])
    println("")
    println("Jacobian diagnostics saved in:")
    println(dirs["jacobian_diagnostics"])
    println("")
    println("Physical validity saved in:")
    println(dirs["physical_validity"])
    println("")
    println("Interactive 3D plots saved in:")
    println(dirs["interactive_3d"])
    println("=========================================================\n")

    return results
end

###############################################################
# 7. Main
###############################################################

function main()
    println("Calling main() now...")
    flush(stdout)

    println("Entered main() function.")
    flush(stdout)

    dir = @__DIR__
    println("Script directory: $dir")
    flush(stdout)

    ensure_dir(joinpath(dir, "results"))
    println("Results root folder created or already exists.")
    flush(stdout)

    result = make_baseline_experiment(
        seed = 1234,
        run_name = "robertson_baseline_no_early_stopping_seed_1234",
        n_epoch = 50000,
        ntotal = 50,
        batch_size = 50,
        n_plot = 200,
        patience = 1000,
        min_delta = 1e-8,
        warmup_epochs = 500,
        stop_metric = :full_data_loss
    )

    println("Baseline Robertson whole-dataset experiment completed.")
    return result
end

main()