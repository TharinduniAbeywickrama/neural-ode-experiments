
###############################################################
# J+K Regularized Neural ODE for Lotka-Volterra System
#
# Matched to baseline_robert.jl for:
#   - network width and depth
#   - activation function
#   - optimizer
#   - solver
#   - solver tolerances
#   - number of trajectory points
#   - batch size
#   - plotting frequency
#   - no early stopping; always runs all requested epochs
#   - records the first performance-plateau epoch
#
# Added phase-space analysis:
#   1. True vs predicted phase portrait
#   2. Direction arrows
#   3. Positive equilibrium point
#   4. Invariant contours
#   5. Phase-space error over time
#   6. Radial/orbit drift relative to equilibrium
#   7. Multiple unseen-initial-condition tests
#   8. Multi-orbit true vs predicted phase portrait
#   9. Phase-space and invariant summary CSV files
###############################################################

using OrdinaryDiffEq
#using SciMLBase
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

###############################################################
# 0. Global settings
###############################################################

const GLOBAL_SEED = 1234
Random.seed!(GLOBAL_SEED)

const COLORS = Dict(
    "blue"   => "#1f77b4",
    "orange" => "#ff7f0e",
    "green"  => "#2ca02c",
    "purple" => "#9467bd",
    "red"    => "#d62728",
    "brown"  => "#8c564b",
    "pink"   => "#e377c2",
    "gray"   => "#7f7f7f"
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

function to_float_plot_vector(x)
    return [ismissing(v) ? NaN : Float64(v) for v in x]
end

function has_nonfinite(x)
    return any(z -> !isfinite(z), x)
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
# 2. True Lotka-Volterra system
###############################################################

function lotka_volterra!(du, u, p, t)
    x, y = u
    α, β, γ, δ = p

    du[1] = α * x - β * x * y
    du[2] = γ * x * y - δ * y

    return nothing
end

###############################################################
# 3. Lotka-Volterra invariant and equilibrium
###############################################################

function lv_invariant(u, params)
    x, y = u
    α, β, γ, δ = params

    x_safe = max(x, 1e-12)
    y_safe = max(y, 1e-12)

    return γ * x_safe - δ * log(x_safe) +
           β * y_safe - α * log(y_safe)
end

function invariant_error(pred, params, H0)
    vals = [
        lv_invariant(pred[:, i], params)
        for i in 1:size(pred, 2)
    ]

    return abs.(vals .- H0), vals
end

function positive_equilibrium(params)
    α, β, γ, δ = params
    return Float64[δ / γ, α / β]
end

###############################################################
# 4. Metrics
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
    return [
        mean((pred[i, :] .- truth[i, :]).^2)
        for i in 1:size(truth, 1)
    ]
end

function per_state_mae(pred, truth)
    return [
        mean(abs.(pred[i, :] .- truth[i, :]))
        for i in 1:size(truth, 1)
    ]
end

function positivity_violation(pred)
    return sum(max.(0.0, .-pred))
end

function negativity_count(pred)
    return count(x -> x < 0.0, pred)
end

function final_state_error(pred, truth)
    return norm(pred[:, end] .- truth[:, end])
end

function divergence_flag(pred; threshold=1e6)
    if has_nonfinite(pred)
        return true
    end

    return maximum(abs.(pred)) > threshold
end

function peak_to_peak_amplitude(v)
    return maximum(v) - minimum(v)
end

function phase_space_error(pred, truth)
    return [
        norm(pred[:, i] .- truth[:, i])
        for i in 1:size(truth, 2)
    ]
end

function phase_space_rmse(pred, truth)
    e = phase_space_error(pred, truth)
    return sqrt(mean(e.^2))
end

function phase_space_mae(pred, truth)
    e = phase_space_error(pred, truth)
    return mean(e)
end

function orbit_radius_around_equilibrium(path, equilibrium)
    return [
        norm(path[:, i] .- equilibrium)
        for i in 1:size(path, 2)
    ]
end

function orbit_radius_error(pred, truth, equilibrium)
    r_pred = orbit_radius_around_equilibrium(pred, equilibrium)
    r_true = orbit_radius_around_equilibrium(truth, equilibrium)
    return abs.(r_pred .- r_true), r_pred, r_true
end

###############################################################
# 5. Static plot helpers
###############################################################

function save_prediction_plot(tsteps, truth, pred, filepath; title_text="Prediction vs Truth")
    labels = ["Prey x", "Predator y"]

    fig, axs = subplots(2, 1, figsize=(9, 7))

    for i in 1:2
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
            label="J+K prediction",
            linewidth=2.0,
            linestyle="--",
            color=COLORS["orange"]
        )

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
    labels = ["x", "y"]
    err = abs.(pred .- truth)

    fig, axs = subplots(2, 1, figsize=(9, 7))

    for i in 1:2
        ax = axs[i]

        ax.plot(
            tsteps,
            err[i, :],
            label="Absolute error $(labels[i])",
            linewidth=2.0,
            color=i == 1 ? COLORS["blue"] : COLORS["orange"]
        )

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
    labels = ["x", "y"]
    rel_err = abs.(pred .- truth) ./ (abs.(truth) .+ 1e-12)

    fig, axs = subplots(2, 1, figsize=(9, 7))

    for i in 1:2
        ax = axs[i]
        ax.plot(
            tsteps,
            rel_err[i, :],
            linewidth=2.0,
            label="Relative error $(labels[i])",
            color=i == 1 ? COLORS["blue"] : COLORS["orange"]
        )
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
    naccept_float = to_float_plot_vector(naccept)
    nreject_float = to_float_plot_vector(nreject)

    fig, ax = subplots(figsize=(8, 5))

    ax.plot(epoch, naccept_float, linewidth=2.0, label="Accepted steps", color=COLORS["green"])
    ax.plot(epoch, nreject_float, linewidth=2.0, label="Rejected steps", color=COLORS["red"])

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Step count")
    ax.set_title("Accepted and rejected solver steps")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_physical_validity_plot(tsteps, pred, H_error, filepath)
    neg = vec(sum(max.(0.0, .-pred), dims=1))

    fig, axs = subplots(1, 2, figsize=(13, 4))

    axs[1].plot(tsteps, neg, linewidth=2.0, color=COLORS["red"])
    axs[1].set_xlabel("Time")
    axs[1].set_ylabel("Total negativity")
    axs[1].set_title("Positivity violation")
    axs[1].grid(true, alpha=0.3)

    axs[2].plot(tsteps, H_error, linewidth=2.0, color=COLORS["purple"])
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Time")
    axs[2].set_ylabel("|H(t) - H(0)|")
    axs[2].set_title("Lotka-Volterra invariant error")
    axs[2].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_jacobian_diagnostics_plot(tsteps, max_real_eigs, spectral_radii, filepath)
    fig, axs = subplots(1, 2, figsize=(13, 4))

    axs[1].plot(tsteps, max_real_eigs, linewidth=2.0, color=COLORS["purple"])
    axs[1].axhline(0.0, color=COLORS["red"], linestyle=":", linewidth=2.0)
    axs[1].set_xlabel("Time")
    axs[1].set_ylabel("max Re(λ(J))")
    axs[1].set_title("Jacobian maximum real eigenvalue")
    axs[1].grid(true, alpha=0.3)

    axs[2].plot(tsteps, spectral_radii, linewidth=2.0, color=COLORS["green"])
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Time")
    axs[2].set_ylabel("Spectral radius ρ(J)")
    axs[2].set_title("Jacobian spectral radius")
    axs[2].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_eigen_complex_plane_plot(eig_real, eig_imag, filepath)
    fig, ax = subplots(figsize=(7, 6))

    ax.scatter(
        eig_real,
        eig_imag,
        s=30,
        alpha=0.75,
        color=COLORS["purple"],
        label="Jacobian eigenvalues"
    )

    ax.axvline(0.0, color=COLORS["red"], linestyle=":", linewidth=2.0)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0)

    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.set_title("Eigenvalue complex plane")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

###############################################################
# 6. Phase-space analysis plotting
###############################################################

function add_direction_arrows!(ax, path; number_of_arrows=10, color="black")
    n = size(path, 2)
    if n < 3
        return
    end

    indices = unique(round.(Int, range(2, n - 1, length=min(number_of_arrows, n - 2))))

    for i in indices
        dx = path[1, i + 1] - path[1, i]
        dy = path[2, i + 1] - path[2, i]

        ax.annotate(
            "",
            xy=(path[1, i + 1], path[2, i + 1]),
            xytext=(path[1, i], path[2, i]),
            arrowprops=Dict(
                "arrowstyle" => "->",
                "color" => color,
                "lw" => 1.0,
                "alpha" => 0.8
            )
        )
    end
end

function invariant_grid(params, xgrid, ygrid)
    H = zeros(Float64, length(ygrid), length(xgrid))

    for j in eachindex(ygrid)
        for i in eachindex(xgrid)
            H[j, i] = lv_invariant([xgrid[i], ygrid[j]], params)
        end
    end

    return H
end

function save_enhanced_phase_portrait(
    truth,
    pred,
    params,
    equilibrium,
    filepath
)
    x_max = 1.15 * max(maximum(truth[1, :]), maximum(pred[1, :]), equilibrium[1])
    y_max = 1.15 * max(maximum(truth[2, :]), maximum(pred[2, :]), equilibrium[2])

    xgrid = collect(range(1e-3, x_max, length=180))
    ygrid = collect(range(1e-3, y_max, length=180))
    Hgrid = invariant_grid(params, xgrid, ygrid)

    fig, ax = subplots(figsize=(8, 7))

    contour_set = ax.contour(
        xgrid,
        ygrid,
        Hgrid,
        levels=10,
        colors="0.75",
        linewidths=0.8
    )

    ax.clabel(contour_set, inline=true, fontsize=7)

    ax.plot(
        truth[1, :],
        truth[2, :],
        linewidth=2.6,
        label="Truth orbit",
        color=COLORS["blue"]
    )

    ax.plot(
        pred[1, :],
        pred[2, :],
        linewidth=2.2,
        linestyle="--",
        label="J+K NODE orbit",
        color=COLORS["orange"]
    )

    add_direction_arrows!(
        ax,
        truth;
        number_of_arrows=10,
        color=COLORS["blue"]
    )

    add_direction_arrows!(
        ax,
        pred;
        number_of_arrows=10,
        color=COLORS["orange"]
    )

    ax.scatter(
        truth[1, 1],
        truth[2, 1],
        s=65,
        color=COLORS["green"],
        label="Initial state",
        zorder=5
    )

    ax.scatter(
        equilibrium[1],
        equilibrium[2],
        s=75,
        marker="*",
        color=COLORS["red"],
        label="Positive equilibrium",
        zorder=6
    )

    ax.set_xlabel("Prey x")
    ax.set_ylabel("Predator y")
    ax.set_title("Enhanced Lotka-Volterra phase portrait")
    ax.grid(true, alpha=0.25)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=200, bbox_inches="tight")
    close(fig)
end

function save_phase_space_error_plot(
    tsteps,
    phase_error,
    radius_error,
    filepath
)
    fig, axs = subplots(1, 2, figsize=(13, 4))

    axs[1].plot(
        tsteps,
        phase_error,
        linewidth=2.0,
        color=COLORS["red"]
    )
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Time")
    axs[1].set_ylabel("Euclidean phase error")
    axs[1].set_title("Phase-space trajectory error")
    axs[1].grid(true, alpha=0.3)

    axs[2].plot(
        tsteps,
        radius_error,
        linewidth=2.0,
        color=COLORS["purple"]
    )
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Time")
    axs[2].set_ylabel("|r_pred - r_true|")
    axs[2].set_title("Orbit-radius error around equilibrium")
    axs[2].grid(true, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=180, bbox_inches="tight")
    close(fig)
end

function save_multi_orbit_phase_portrait(
    true_orbits,
    pred_orbits,
    initial_conditions,
    equilibrium,
    filepath
)
    fig, ax = subplots(figsize=(8, 7))

    orbit_colors = [
        COLORS["blue"],
        COLORS["green"],
        COLORS["purple"],
        COLORS["brown"],
        COLORS["pink"],
        COLORS["gray"]
    ]

    for i in eachindex(true_orbits)
        color = orbit_colors[mod1(i, length(orbit_colors))]

        truth = true_orbits[i]
        pred = pred_orbits[i]

        ax.plot(
            truth[1, :],
            truth[2, :],
            linewidth=2.0,
            color=color,
            label="Truth IC $(initial_conditions[i])"
        )

        ax.plot(
            pred[1, :],
            pred[2, :],
            linewidth=1.8,
            linestyle="--",
            color=color,
            alpha=0.85
        )

        ax.scatter(
            initial_conditions[i][1],
            initial_conditions[i][2],
            s=30,
            color=color
        )
    end

    ax.scatter(
        equilibrium[1],
        equilibrium[2],
        s=90,
        marker="*",
        color=COLORS["red"],
        label="Positive equilibrium",
        zorder=10
    )

    ax.set_xlabel("Prey x")
    ax.set_ylabel("Predator y")
    ax.set_title("Generalization across unseen initial conditions")
    ax.grid(true, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(filepath, dpi=200, bbox_inches="tight")
    close(fig)
end

###############################################################
# 7. Interactive 3D HTML plots
###############################################################

function save_interactive_3d_trajectory_html(tsteps, truth, pred, filepath)
    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script>
<title>Interactive 3D Lotka-Volterra Trajectory</title>
</head>
<body>
<div id="plot" style="width:100%;height:850px;"></div>
<script>
const truthTrace = {
    x: $(jsvec(tsteps)),
    y: $(jsvec(truth[1, :])),
    z: $(jsvec(truth[2, :])),
    mode: "lines",
    type: "scatter3d",
    name: "Truth",
    line: {color: "$(COLORS["blue"])", width: 6}
};

const predTrace = {
    x: $(jsvec(tsteps)),
    y: $(jsvec(pred[1, :])),
    z: $(jsvec(pred[2, :])),
    mode: "lines",
    type: "scatter3d",
    name: "J+K prediction",
    line: {color: "$(COLORS["orange"])", width: 5}
};

const layout = {
    title: "Interactive 3D Lotka-Volterra trajectory: time-x-y",
    scene: {
        xaxis: {title: "time"},
        yaxis: {title: "prey x"},
        zaxis: {title: "predator y"}
    },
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

    zrows = String[]
    for i in 1:2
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
    x: $(jsvec(tsteps)),
    y: [1, 2],
    z: $zstr,
    type: "surface",
    colorscale: "Viridis",
    name: "Absolute error"
};

const layout = {
    title: "Interactive 3D error surface: state error over time",
    scene: {
        xaxis: {title: "time"},
        yaxis: {title: "State index: 1=x, 2=y"},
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

###############################################################
# 8. Build and train J+K Lotka-Volterra experiment
###############################################################

function make_lotka_volterra_jk_experiment(;
    seed=GLOBAL_SEED,
    run_name="lotka_volterra_JK_seed_1234",
    n_epoch=50000,
    ntotal=50,
    batch_size=50,
    n_plot=200,
    lr=0.005,
    lambda_j=1e-5,
    lambda_k=1e-5,
    patience=1000,
    min_delta=1e-8,
    warmup_epochs=500,
    stop_metric=:full_data_loss
)
    Random.seed!(seed)

    dir = @__DIR__
    base_dir = joinpath(dir, "results", run_name)
    dirs = make_output_dirs(base_dir)

    println("===================================================")
    println("Running J+K regularized Neural ODE on Lotka-Volterra")
    println("Seed: $seed")
    println("Run name: $run_name")
    println("Network width/depth matched to baseline_robert.jl")
    println("Solver matched to baseline Lotka-Volterra and jk_rober.jl")
    println("λJ: $lambda_j")
    println("λK: $lambda_k")
    println("Early stopping disabled")
    println("Performance plateau will be detected and recorded, but training will continue")
    println("===================================================")
    println("Output directory:")
    println(base_dir)

    ###########################################################
    # Settings matched to baseline_robert.jl
    ###########################################################

    abstol = 1e-6
    reltol = 1e-6

    u0 = Float64[1.0, 1.0]

    lv_params = Float64[
        1.5,  # α
        1.0,  # β
        1.0,  # γ
        3.0   # δ
    ]

    tspan = (0.0, 20.0)
    t_end = tspan[2]

    tsteps = collect(range(tspan[1], tspan[2], length=ntotal))

    batch_size = min(batch_size, ntotal)

    opt = ADAMW(lr, (0.9, 0.999), 1e-6)

    # Same adaptive solver combination as Robertson baseline.
    ode_solver = AutoTsit5(Rosenbrock23(autodiff=false))

    ###########################################################
    # True Lotka-Volterra trajectory
    ###########################################################

    prob_true = ODEProblem(lotka_volterra!, u0, tspan, lv_params)

    sol_true = solve(
        prob_true,
        ode_solver;
        saveat=tsteps,
        abstol=1e-10,
        reltol=1e-10
    )

    if sol_true.retcode != ReturnCode.Success
        error("True Lotka-Volterra solve failed with retcode $(sol_true.retcode)")
    end

    normdata = Array(sol_true)

    yscale = maximum(normdata, dims=2)
    yscale_ = vec(yscale[:, 1])

    H0 = lv_invariant(u0, lv_params)
    equilibrium = positive_equilibrium(lv_params)

    CSV.write(
        joinpath(dirs["data"], "true_lotka_volterra_data.csv"),
        DataFrame(
            time=tsteps,
            true_x=normdata[1, :],
            true_y=normdata[2, :]
        )
    )

    ###########################################################
    # Neural ODE model matched to baseline_robert.jl
    ###########################################################

    nstate = 2
    node = 5

    dudt_nn = Chain(
        Dense(nstate, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, nstate)
    )

    dudt_nn = Flux.f64(dudt_nn)

    p, re = Flux.destructure(dudt_nn)

    function rhs(u, p)
        nn = re(p)
        return nn(u) .* yscale_ ./ t_end
    end

    function dudt!(du, u, p, t)
        du .= rhs(u, p)
        return nothing
    end

    prob_node = ODEProblem(dudt!, u0, tspan)

    ###########################################################
    # Solve model prediction
    ###########################################################

    function solve_pred(p, sample::Int; initial_condition=u0)
        sample = min(sample, ntotal)
        ts = tsteps[1:sample]

        local_prob = ODEProblem(dudt!, initial_condition, (0.0, ts[end]), p)

        sol = solve(
            local_prob,
            ode_solver;
            saveat=ts,
            abstol=abstol,
            reltol=reltol
        )

        if sol.retcode != ReturnCode.Success
            pred = fill(NaN, nstate, sample)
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
    # Differentiable J+K regularization and diagnostics
    ###########################################################

    function diagnostic_terms(p, pred, ts)
        kinetic_vals = zeros(Float64, length(ts))
        jac_vals = zeros(Float64, length(ts))
        max_real_eig_vals = zeros(Float64, length(ts))
        spectral_radius_vals = zeros(Float64, length(ts))

        eig1_real_vals = zeros(Float64, length(ts))
        eig1_imag_vals = zeros(Float64, length(ts))
        eig2_real_vals = zeros(Float64, length(ts))
        eig2_imag_vals = zeros(Float64, length(ts))

        p_val = ForwardDiff.value.(p)

        for i in eachindex(ts)
            u = ForwardDiff.value.(pred[:, i])

            if has_nonfinite(u)
                kinetic_vals[i] = NaN
                jac_vals[i] = NaN
                max_real_eig_vals[i] = NaN
                spectral_radius_vals[i] = NaN
                eig1_real_vals[i] = NaN
                eig1_imag_vals[i] = NaN
                eig2_real_vals[i] = NaN
                eig2_imag_vals[i] = NaN
                continue
            end

            fu = rhs(u, p_val)
            kinetic_vals[i] = sum(abs2, fu)

            Ju = ForwardDiff.jacobian(x -> rhs(x, p_val), u)
            jac_vals[i] = sum(abs2, Ju)

            ev = eigvals(Ju)

            max_real_eig_vals[i] = maximum(real.(ev))
            spectral_radius_vals[i] = maximum(abs.(ev))

            eig1_real_vals[i] = real(ev[1])
            eig1_imag_vals[i] = imag(ev[1])
            eig2_real_vals[i] = real(ev[2])
            eig2_imag_vals[i] = imag(ev[2])
        end

        kinetic_reg = trapz_irregular(ts, finite_or_zero_vector(kinetic_vals)) / max(ts[end], eps())
        jac_reg = trapz_irregular(ts, finite_or_zero_vector(jac_vals)) / max(ts[end], eps())

        return (
            kinetic_reg=kinetic_reg,
            jac_reg=jac_reg,
            max_real_eigs=max_real_eig_vals,
            spectral_radii=spectral_radius_vals,
            eig1_real=eig1_real_vals,
            eig1_imag=eig1_imag_vals,
            eig2_real=eig2_real_vals,
            eig2_imag=eig2_imag_vals
        )
    end

    ###########################################################
    # J+K regularized loss
    ###########################################################

    function loss_parts(p, sample::Int=ntotal)
        sample = min(sample, ntotal)

        pred, retcode, nfe, step_count, naccept, nreject =
            solve_pred(p, sample)

        ts = tsteps[1:sample]

        if retcode != ReturnCode.Success || has_nonfinite(pred)
            return Inf, Inf, NaN, NaN, nfe, step_count, naccept, nreject, pred
        end

        data_loss = mae(
            pred ./ yscale,
            normdata[:, 1:size(pred, 2)] ./ yscale
        )

        diag = diagnostic_terms(p, pred, ts)

        total_loss =
            data_loss +
            lambda_k * diag.kinetic_reg +
            lambda_j * diag.jac_reg

        return (
            total_loss,
            data_loss,
            diag.kinetic_reg,
            diag.jac_reg,
            nfe,
            step_count,
            naccept,
            nreject,
            pred
        )
    end

    ###########################################################
    # Full evaluation
    ###########################################################

    function eval_full(p)
        pred, retcode, nfe, step_count, naccept, nreject =
            solve_pred(p, ntotal)

        truth = normdata

        if retcode != ReturnCode.Success || has_nonfinite(pred)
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
                "positivity_violation" => NaN,
                "negativity_count" => 0,
                "final_state_error" => NaN,
                "diverged" => true,
                "invariant_error" => fill(NaN, ntotal),
                "invariant_values" => fill(NaN, ntotal),
                "mean_invariant_error" => NaN,
                "max_invariant_error" => NaN,
                "phase_error" => fill(NaN, ntotal),
                "phase_mae" => NaN,
                "phase_rmse" => NaN,
                "radius_error" => fill(NaN, ntotal),
                "mean_radius_error" => NaN,
                "max_radius_error" => NaN,
                "max_real_eigs" => fill(NaN, ntotal),
                "spectral_radii" => fill(NaN, ntotal),
                "eig1_real" => fill(NaN, ntotal),
                "eig1_imag" => fill(NaN, ntotal),
                "eig2_real" => fill(NaN, ntotal),
                "eig2_imag" => fill(NaN, ntotal),
                "mean_max_real_eig" => NaN,
                "max_max_real_eig" => NaN,
                "mean_spectral_radius" => NaN,
                "max_spectral_radius" => NaN
            )
        end

        mae_full = mae_metric(pred, truth)
        mse_full = mse_metric(pred, truth)
        rel_full = relative_error(pred, truth)

        normalized_data_loss = mae(
            pred ./ yscale,
            truth ./ yscale
        )

        H_error, H_vals = invariant_error(pred, lv_params, H0)

        phase_error_values = phase_space_error(pred, truth)
        radius_error_values, _, _ =
            orbit_radius_error(pred, truth, equilibrium)

        diag = diagnostic_terms(p, pred, tsteps)

        return Dict(
            "pred" => pred,
            "truth" => truth,
            "retcode" => string(retcode),
            "total_loss" =>
                normalized_data_loss +
                lambda_k * diag.kinetic_reg +
                lambda_j * diag.jac_reg,
            "data_loss" => normalized_data_loss,
            "kinetic_reg" => diag.kinetic_reg,
            "jac_reg" => diag.jac_reg,
            "nfe" => nfe,
            "step_count" => step_count,
            "naccept" => naccept,
            "nreject" => nreject,
            "mae_full" => mae_full,
            "mse_full" => mse_full,
            "rel_full" => rel_full,
            "positivity_violation" => positivity_violation(pred),
            "negativity_count" => negativity_count(pred),
            "final_state_error" => final_state_error(pred, truth),
            "diverged" => divergence_flag(pred),
            "invariant_error" => H_error,
            "invariant_values" => H_vals,
            "mean_invariant_error" => mean(H_error),
            "max_invariant_error" => maximum(H_error),
            "phase_error" => phase_error_values,
            "phase_mae" => phase_space_mae(pred, truth),
            "phase_rmse" => phase_space_rmse(pred, truth),
            "radius_error" => radius_error_values,
            "mean_radius_error" => mean(radius_error_values),
            "max_radius_error" => maximum(radius_error_values),
            "max_real_eigs" => diag.max_real_eigs,
            "spectral_radii" => diag.spectral_radii,
            "eig1_real" => diag.eig1_real,
            "eig1_imag" => diag.eig1_imag,
            "eig2_real" => diag.eig2_real,
            "eig2_imag" => diag.eig2_imag,
            "mean_max_real_eig" => safe_mean(diag.max_real_eigs),
            "max_max_real_eig" => safe_maximum(diag.max_real_eigs),
            "mean_spectral_radius" => safe_mean(diag.spectral_radii),
            "max_spectral_radius" => safe_maximum(diag.spectral_radii)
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
    list_full_posviol   = Float64[]
    list_full_invariant = Float64[]
    list_full_phase_mae = Float64[]
    list_full_phase_rmse = Float64[]
    list_full_radius_error = Float64[]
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

        total_loss, data_loss, kdiag, jdiag, nfe,
        step_count, naccept, nreject, pred =
            loss_parts(p, sample)

        grad = ForwardDiff.gradient(
            pp -> begin
                l, _, _, _, _, _, _, _, _ =
                    loss_parts(pp, sample)
                return l
            end,
            p
        )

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
        push!(list_full_posviol, full_eval["positivity_violation"])
        push!(list_full_invariant, full_eval["max_invariant_error"])
        push!(list_full_phase_mae, full_eval["phase_mae"])
        push!(list_full_phase_rmse, full_eval["phase_rmse"])
        push!(list_full_radius_error, full_eval["max_radius_error"])
        push!(list_full_maxeig, full_eval["max_max_real_eig"])

        current_metric = if stop_metric == :full_data_loss
            full_eval["data_loss"]
        elseif stop_metric == :full_total_loss
            full_eval["total_loss"]
        elseif stop_metric == :full_mae
            full_eval["mae_full"]
        elseif stop_metric == :full_mse
            full_eval["mse_full"]
        else
            full_eval["data_loss"]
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
                "[%s] seed=%d epoch=%d | total=%.4e | data=%.4e | J=%.3e | K=%.3e | λJ*J=%.3e | λK*K=%.3e | full_MAE=%.4e | full_MSE=%.4e | phase_RMSE=%.4e | max_H_err=%.3e | grad=%.3e | NFE=%d | steps=%d | max_ReEig=%.3e | patience=%d\n",
                run_name,
                seed,
                epoch,
                total_loss,
                data_loss,
                jdiag,
                kdiag,
                lambda_j * jdiag,
                lambda_k * kdiag,
                full_eval["mae_full"],
                full_eval["mse_full"],
                full_eval["phase_rmse"],
                full_eval["max_invariant_error"],
                grad_norm,
                full_eval["nfe"],
                full_eval["step_count"],
                full_eval["max_max_real_eig"],
                no_improve_count
            )
        end

        if epoch % n_plot == 0
            save_prediction_plot(
                tsteps,
                full_eval["truth"],
                full_eval["pred"],
                joinpath(
                    dirs["trajectory_accuracy"],
                    "pred_epoch_$(lpad(epoch, 6, '0')).png"
                );
                title_text="$(run_name): prediction at epoch $epoch"
            )

            save_loss_grad_plot(
                list_epoch,
                list_total_loss,
                list_data_loss,
                list_full_data,
                list_grad,
                joinpath(
                    dirs["training_dynamics"],
                    "loss_grad_epoch_$(lpad(epoch, 6, '0')).png"
                )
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
        end
    end

    stopped_epoch = n_epoch
    stopped_time = time() - t0

    final_eval =
        isnothing(best_full_eval) ?
        eval_full(best_p) :
        best_full_eval

    ###########################################################
    # Final extracted values
    ###########################################################

    pred = final_eval["pred"]
    truth = final_eval["truth"]

    max_real_eigs = final_eval["max_real_eigs"]
    spectral_radii = final_eval["spectral_radii"]

    eig1_real = final_eval["eig1_real"]
    eig1_imag = final_eval["eig1_imag"]
    eig2_real = final_eval["eig2_real"]
    eig2_imag = final_eval["eig2_imag"]

    H_error = final_eval["invariant_error"]
    H_vals = final_eval["invariant_values"]

    phase_error_values = final_eval["phase_error"]
    radius_error_values = final_eval["radius_error"]

    state_mse = per_state_mse(pred, truth)
    state_mae = per_state_mae(pred, truth)

    amp_true_x = peak_to_peak_amplitude(truth[1, :])
    amp_true_y = peak_to_peak_amplitude(truth[2, :])
    amp_pred_x = peak_to_peak_amplitude(pred[1, :])
    amp_pred_y = peak_to_peak_amplitude(pred[2, :])

    ###########################################################
    # Unseen initial-condition phase-space tests
    ###########################################################

    unseen_initial_conditions = [
        Float64[0.8, 0.8],
        Float64[1.5, 1.0],
        Float64[2.0, 2.0],
        Float64[4.0, 1.0],
        Float64[5.0, 2.0]
    ]

    true_orbits = Matrix{Float64}[]
    pred_orbits = Matrix{Float64}[]

    generalization_rows = DataFrame(
        initial_x=Float64[],
        initial_y=Float64[],
        phase_mae=Float64[],
        phase_rmse=Float64[],
        max_invariant_error=Float64[],
        positivity_violation=Float64[],
        negativity_count=Int[],
        solver_retcode=String[]
    )

    for ic in unseen_initial_conditions
        true_prob_ic = ODEProblem(lotka_volterra!, ic, tspan, lv_params)

        true_sol_ic = solve(
            true_prob_ic,
            ode_solver;
            saveat=tsteps,
            abstol=1e-10,
            reltol=1e-10
        )

        pred_ic, retcode_ic, _, _, _, _ =
            solve_pred(best_p, ntotal; initial_condition=ic)

        if (
            true_sol_ic.retcode == ReturnCode.Success &&
            retcode_ic == ReturnCode.Success &&
            !has_nonfinite(pred_ic)
        )
            truth_ic = Array(true_sol_ic)
            push!(true_orbits, truth_ic)
            push!(pred_orbits, pred_ic)

            H0_ic = lv_invariant(ic, lv_params)
            H_error_ic, _ =
                invariant_error(pred_ic, lv_params, H0_ic)

            push!(
                generalization_rows,
                (
                    ic[1],
                    ic[2],
                    phase_space_mae(pred_ic, truth_ic),
                    phase_space_rmse(pred_ic, truth_ic),
                    maximum(H_error_ic),
                    positivity_violation(pred_ic),
                    negativity_count(pred_ic),
                    string(retcode_ic)
                )
            )
        end
    end

    ###########################################################
    # Data frames
    ###########################################################

    log_df = DataFrame(
        epoch=list_epoch,
        batch_total_loss=list_total_loss,
        batch_data_loss=list_data_loss,
        batch_kinetic_regularization=list_kdiag,
        batch_weighted_kinetic=lambda_k .* list_kdiag,
        batch_jacobian_regularization=list_jdiag,
        batch_weighted_jacobian=lambda_j .* list_jdiag,
        grad_norm=list_grad,
        batch_nfe=list_nfe,
        batch_step_count=list_steps,
        batch_naccept=list_naccept,
        batch_nreject=list_nreject,
        wall_time=list_time,
        full_mae=list_full_data,
        full_mse=list_full_mse,
        full_nfe=list_full_nfe,
        full_step_count=list_full_steps,
        full_naccept=list_full_naccept,
        full_nreject=list_full_nreject,
        full_jacobian_regularization=list_full_jdiag,
        full_weighted_jacobian=lambda_j .* list_full_jdiag,
        full_kinetic_regularization=list_full_kdiag,
        full_weighted_kinetic=lambda_k .* list_full_kdiag,
        full_positivity_violation=list_full_posviol,
        full_max_invariant_error=list_full_invariant,
        full_phase_mae=list_full_phase_mae,
        full_phase_rmse=list_full_phase_rmse,
        full_max_radius_error=list_full_radius_error,
        full_max_real_eig=list_full_maxeig
    )

    pred_df = DataFrame(
        time=tsteps,
        true_x=truth[1, :],
        true_y=truth[2, :],
        pred_x=pred[1, :],
        pred_y=pred[2, :],
        abs_err_x=abs.(pred[1, :] .- truth[1, :]),
        abs_err_y=abs.(pred[2, :] .- truth[2, :]),
        rel_err_x=abs.(pred[1, :] .- truth[1, :]) ./ (abs.(truth[1, :]) .+ 1e-12),
        rel_err_y=abs.(pred[2, :] .- truth[2, :]) ./ (abs.(truth[2, :]) .+ 1e-12),
        phase_space_error=phase_error_values,
        orbit_radius_error=radius_error_values,
        invariant_H=H_vals,
        invariant_error=H_error,
        jacobian_max_real_eig=max_real_eigs,
        jacobian_spectral_radius=spectral_radii,
        eig1_real=eig1_real,
        eig1_imag=eig1_imag,
        eig2_real=eig2_real,
        eig2_imag=eig2_imag
    )

    metrics_df = DataFrame(
        seed=seed,
        run_name=run_name,
        model="lotka_volterra_neural_ode_JK_regularized",
        alpha=lv_params[1],
        beta=lv_params[2],
        gamma=lv_params[3],
        delta=lv_params[4],
        equilibrium_x=equilibrium[1],
        equilibrium_y=equilibrium[2],
        learning_rate=lr,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        ntotal=ntotal,
        max_epoch_budget=n_epoch,
        early_stopped=false,
        stopped_epoch=stopped_epoch,
        stopped_time=stopped_time,
        plateau_detected=plateau_detected,
        plateau_epoch=plateau_epoch,
        plateau_time=plateau_time,
        plateau_best_epoch=plateau_best_epoch,
        plateau_best_metric=plateau_best_metric,
        best_epoch=best_epoch,
        best_time=best_time,
        best_metric=best_metric,
        solver_retcode=final_eval["retcode"],
        full_mae=final_eval["mae_full"],
        full_mse=final_eval["mse_full"],
        full_relative_error=final_eval["rel_full"],
        phase_mae=final_eval["phase_mae"],
        phase_rmse=final_eval["phase_rmse"],
        mean_orbit_radius_error=final_eval["mean_radius_error"],
        max_orbit_radius_error=final_eval["max_radius_error"],
        mse_x=state_mse[1],
        mse_y=state_mse[2],
        mae_x=state_mae[1],
        mae_y=state_mae[2],
        final_state_error=final_eval["final_state_error"],
        positivity_violation=final_eval["positivity_violation"],
        negativity_count=final_eval["negativity_count"],
        mean_invariant_error=final_eval["mean_invariant_error"],
        max_invariant_error=final_eval["max_invariant_error"],
        true_amplitude_x=amp_true_x,
        true_amplitude_y=amp_true_y,
        pred_amplitude_x=amp_pred_x,
        pred_amplitude_y=amp_pred_y,
        amplitude_error_x=abs(amp_pred_x - amp_true_x),
        amplitude_error_y=abs(amp_pred_y - amp_true_y),
        diverged=final_eval["diverged"],
        final_nfe=final_eval["nfe"],
        final_step_count=final_eval["step_count"],
        final_naccept=final_eval["naccept"],
        final_nreject=final_eval["nreject"],
        kinetic_regularization=final_eval["kinetic_reg"],
        jacobian_regularization=final_eval["jac_reg"],
        weighted_kinetic_regularization=lambda_k * final_eval["kinetic_reg"],
        weighted_jacobian_regularization=lambda_j * final_eval["jac_reg"],
        mean_jacobian_max_real_eig=final_eval["mean_max_real_eig"],
        max_jacobian_max_real_eig=final_eval["max_max_real_eig"],
        mean_jacobian_spectral_radius=final_eval["mean_spectral_radius"],
        max_jacobian_spectral_radius=final_eval["max_spectral_radius"]
    )

    training_summary_df = DataFrame(
        seed=seed,
        learning_rate=lr,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        final_batch_total_loss=last(list_total_loss),
        final_batch_data_loss=last(list_data_loss),
        final_full_mae=final_eval["mae_full"],
        final_full_mse=final_eval["mse_full"],
        min_full_mae=safe_minimum(list_full_data),
        min_full_mse=safe_minimum(list_full_mse),
        final_grad_norm=last(list_grad),
        max_grad_norm=safe_maximum(list_grad),
        min_grad_norm=safe_minimum(list_grad),
        stopped_epoch=stopped_epoch,
        stopped_time=stopped_time,
        plateau_detected=plateau_detected,
        plateau_epoch=plateau_epoch,
        plateau_time=plateau_time,
        plateau_best_epoch=plateau_best_epoch,
        plateau_best_metric=plateau_best_metric,
        best_epoch=best_epoch,
        best_metric=best_metric,
        early_stopped=false
    )

    phase_summary_df = DataFrame(
        seed=seed,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        phase_mae=final_eval["phase_mae"],
        phase_rmse=final_eval["phase_rmse"],
        mean_orbit_radius_error=final_eval["mean_radius_error"],
        max_orbit_radius_error=final_eval["max_radius_error"],
        mean_invariant_error=final_eval["mean_invariant_error"],
        max_invariant_error=final_eval["max_invariant_error"],
        equilibrium_x=equilibrium[1],
        equilibrium_y=equilibrium[2]
    )

    numerical_summary_df = DataFrame(
        seed=seed,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        solver_retcode=final_eval["retcode"],
        final_nfe=final_eval["nfe"],
        final_step_count=final_eval["step_count"],
        final_naccept=final_eval["naccept"],
        final_nreject=final_eval["nreject"],
        mean_full_nfe_over_training=safe_mean(list_full_nfe),
        max_full_nfe_over_training=safe_maximum(list_full_nfe),
        mean_full_step_count_over_training=safe_mean(list_full_steps),
        max_full_step_count_over_training=safe_maximum(list_full_steps),
        diverged=final_eval["diverged"]
    )

    jacobian_summary_df = DataFrame(
        seed=seed,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        weighted_jacobian_regularization=lambda_j * final_eval["jac_reg"],
        weighted_kinetic_regularization=lambda_k * final_eval["kinetic_reg"],
        jacobian_frobenius_diagnostic=final_eval["jac_reg"],
        mean_jacobian_max_real_eig=final_eval["mean_max_real_eig"],
        max_jacobian_max_real_eig=final_eval["max_max_real_eig"],
        min_jacobian_max_real_eig=safe_minimum(max_real_eigs),
        mean_jacobian_spectral_radius=final_eval["mean_spectral_radius"],
        max_jacobian_spectral_radius=final_eval["max_spectral_radius"],
        min_jacobian_spectral_radius=safe_minimum(spectral_radii),
        positive_max_real_eig_count=count(
            x -> isfinite(x) && x > 0.0,
            max_real_eigs
        ),
        mean_abs_imag_eig1=safe_mean(abs.(eig1_imag)),
        mean_abs_imag_eig2=safe_mean(abs.(eig2_imag)),
        max_abs_imag_eig1=safe_maximum(abs.(eig1_imag)),
        max_abs_imag_eig2=safe_maximum(abs.(eig2_imag))
    )

    physical_summary_df = DataFrame(
        seed=seed,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        positivity_violation=final_eval["positivity_violation"],
        negativity_count=final_eval["negativity_count"],
        mean_invariant_error=final_eval["mean_invariant_error"],
        max_invariant_error=final_eval["max_invariant_error"],
        final_invariant_error=H_error[end],
        final_state_error=final_eval["final_state_error"]
    )

    ###########################################################
    # Save CSV files
    ###########################################################

    CSV.write(
        joinpath(dirs["training_dynamics"], "training_log.csv"),
        log_df
    )

    CSV.write(
        joinpath(dirs["training_dynamics"], "training_dynamics_summary.csv"),
        training_summary_df
    )

    regularization_summary_df = DataFrame(
        seed=seed,
        learning_rate=lr,
        lambda_j=lambda_j,
        lambda_k=lambda_k,
        final_data_loss=final_eval["data_loss"],
        final_total_loss=final_eval["total_loss"],
        final_jacobian_regularization=final_eval["jac_reg"],
        final_kinetic_regularization=final_eval["kinetic_reg"],
        final_weighted_jacobian=lambda_j * final_eval["jac_reg"],
        final_weighted_kinetic=lambda_k * final_eval["kinetic_reg"]
    )

    CSV.write(
        joinpath(dirs["training_dynamics"], "regularization_summary.csv"),
        regularization_summary_df
    )

    CSV.write(
        joinpath(dirs["trajectory_accuracy"], "trajectory_predictions.csv"),
        pred_df
    )

    CSV.write(
        joinpath(dirs["trajectory_accuracy"], "trajectory_accuracy_summary.csv"),
        metrics_df
    )

    CSV.write(
        joinpath(dirs["phase_space_analysis"], "phase_space_timeseries.csv"),
        pred_df[:, [
            :time,
            :true_x,
            :true_y,
            :pred_x,
            :pred_y,
            :phase_space_error,
            :orbit_radius_error,
            :invariant_H,
            :invariant_error
        ]]
    )

    CSV.write(
        joinpath(dirs["phase_space_analysis"], "phase_space_summary.csv"),
        phase_summary_df
    )

    CSV.write(
        joinpath(dirs["phase_space_analysis"], "unseen_initial_conditions_summary.csv"),
        generalization_rows
    )

    CSV.write(
        joinpath(dirs["numerical_stability"], "numerical_stability_log.csv"),
        log_df[:, [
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
        ]]
    )

    CSV.write(
        joinpath(dirs["numerical_stability"], "numerical_stability_summary.csv"),
        numerical_summary_df
    )

    CSV.write(
        joinpath(dirs["jacobian_diagnostics"], "jacobian_diagnostics_timeseries.csv"),
        pred_df[:, [
            :time,
            :jacobian_max_real_eig,
            :jacobian_spectral_radius,
            :eig1_real,
            :eig1_imag,
            :eig2_real,
            :eig2_imag
        ]]
    )

    CSV.write(
        joinpath(dirs["jacobian_diagnostics"], "jacobian_diagnostics_summary.csv"),
        jacobian_summary_df
    )

    CSV.write(
        joinpath(dirs["physical_validity"], "physical_validity_timeseries.csv"),
        pred_df[:, [
            :time,
            :pred_x,
            :pred_y,
            :invariant_H,
            :invariant_error
        ]]
    )

    CSV.write(
        joinpath(dirs["physical_validity"], "physical_validity_summary.csv"),
        physical_summary_df
    )

    CSV.write(
        joinpath(dirs["data"], "final_metrics_all.csv"),
        metrics_df
    )

    CSV.write(
        joinpath(dirs["data"], "final_predictions_all.csv"),
        pred_df
    )

    CSV.write(
        joinpath(dirs["data"], "training_log_all.csv"),
        log_df
    )

    ###########################################################
    # Save BSON result
    ###########################################################

    results = Dict(
        "seed" => seed,
        "run_name" => run_name,
        "model" => "lotka_volterra_neural_ode_JK_regularized",
        "learning_rate" => lr,
        "lambda_j" => lambda_j,
        "lambda_k" => lambda_k,
        "lv_params" => lv_params,
        "equilibrium" => equilibrium,
        "tsteps" => tsteps,
        "normdata" => normdata,
        "training_log" => log_df,
        "metrics" => metrics_df,
        "regularization_summary" => regularization_summary_df,
        "phase_summary" => phase_summary_df,
        "unseen_initial_conditions_summary" => generalization_rows,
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
    # Save final plots
    ###########################################################

    save_loss_grad_plot(
        list_epoch,
        list_total_loss,
        list_data_loss,
        list_full_data,
        list_grad,
        joinpath(
            dirs["training_dynamics"],
            "final_training_dynamics.png"
        )
    )

    save_prediction_plot(
        tsteps,
        truth,
        pred,
        joinpath(
            dirs["trajectory_accuracy"],
            "final_trajectory_truth_vs_prediction.png"
        );
        title_text="J+K Neural ODE: Lotka-Volterra prediction"
    )

    save_error_plot(
        tsteps,
        truth,
        pred,
        joinpath(
            dirs["trajectory_accuracy"],
            "final_absolute_error_over_time.png"
        )
    )

    save_relative_error_plot(
        tsteps,
        truth,
        pred,
        joinpath(
            dirs["trajectory_accuracy"],
            "final_relative_error_over_time.png"
        )
    )

    save_enhanced_phase_portrait(
        truth,
        pred,
        lv_params,
        equilibrium,
        joinpath(
            dirs["phase_space_analysis"],
            "final_enhanced_phase_portrait.png"
        )
    )

    save_phase_space_error_plot(
        tsteps,
        phase_error_values,
        radius_error_values,
        joinpath(
            dirs["phase_space_analysis"],
            "final_phase_space_error.png"
        )
    )

    if !isempty(true_orbits)
        save_multi_orbit_phase_portrait(
            true_orbits,
            pred_orbits,
            unseen_initial_conditions[1:length(true_orbits)],
            equilibrium,
            joinpath(
                dirs["phase_space_analysis"],
                "final_unseen_initial_conditions_phase_portrait.png"
            )
        )
    end

    save_numerical_stability_plot(
        list_epoch,
        list_full_nfe,
        list_full_steps,
        joinpath(
            dirs["numerical_stability"],
            "final_numerical_stability_nfe_steps.png"
        )
    )

    save_accept_reject_plot(
        list_epoch,
        list_full_naccept,
        list_full_nreject,
        joinpath(
            dirs["numerical_stability"],
            "final_solver_accept_reject_steps.png"
        )
    )

    save_jacobian_diagnostics_plot(
        tsteps,
        max_real_eigs,
        spectral_radii,
        joinpath(
            dirs["jacobian_diagnostics"],
            "final_jacobian_diagnostics.png"
        )
    )

    eig_real_all = vcat(eig1_real, eig2_real)
    eig_imag_all = vcat(eig1_imag, eig2_imag)

    save_eigen_complex_plane_plot(
        eig_real_all,
        eig_imag_all,
        joinpath(
            dirs["jacobian_diagnostics"],
            "final_eigenvalue_complex_plane.png"
        )
    )

    save_physical_validity_plot(
        tsteps,
        pred,
        H_error,
        joinpath(
            dirs["physical_validity"],
            "final_physical_validity.png"
        )
    )

    save_interactive_3d_trajectory_html(
        tsteps,
        truth,
        pred,
        joinpath(
            dirs["interactive_3d"],
            "interactive_3d_trajectory.html"
        )
    )

    save_interactive_3d_error_surface_html(
        tsteps,
        truth,
        pred,
        joinpath(
            dirs["interactive_3d"],
            "interactive_3d_error_surface.html"
        )
    )

    ###########################################################
    # Console summary
    ###########################################################

    println("\n================ FINAL LOTKA-VOLTERRA J+K REGULARIZATION SUMMARY ================")
    println(metrics_df)
    println("================================================================================")
    println("Best epoch: $best_epoch")
    println("Early stopping: disabled")
    println("Completed epoch: $stopped_epoch")
    println("Performance plateau detected: $plateau_detected")
    if plateau_detected
        println("First plateau epoch: $plateau_epoch")
        println("Best epoch when plateau was detected: $plateau_best_epoch")
        println("Best metric when plateau was detected: $plateau_best_metric")
    end
    println("Positive equilibrium: $equilibrium")
    println("Phase-space RMSE: $(final_eval["phase_rmse"])")
    println("Maximum invariant error: $(final_eval["max_invariant_error"])")
    println("Main output folder:")
    println(dirs["base"])
    println("================================================================================\n")

    return results
end

###############################################################
# 9. Main
###############################################################

function main()
    dir = @__DIR__
    ensure_dir(joinpath(dir, "results"))

    result = make_lotka_volterra_jk_experiment(
        seed=1234,
        run_name="lotka_volterra_JK_seed_1234",
        n_epoch=50000,
        ntotal=50,
        batch_size=50,
        n_plot=200,
        lr=0.005,
        lambda_j=1e-5,
        lambda_k=1e-5,
        # These settings detect a performance plateau only.
        # They do not stop training.
        patience=1000,
        min_delta=1e-8,
        warmup_epochs=500,
        stop_metric=:full_data_loss
    )

    println("Lotka-Volterra J+K regularization experiment completed.")
    return result
end

main()
