import AbstractGPs
using Dates: DateTime
using LinearAlgebra: I, Symmetric, cholesky, diag, issuccess
using Random: AbstractRNG, default_rng

# Fixed-speed routing can give distinct targets the same discharge. Only
# retry with a small diagonal adjustment if the covariance is singular.
function discharge_factor(C)
    F = cholesky(Symmetric(C); check=false)
    issuccess(F) && return F.L
    jitter = 1e-12 * maximum(diag(C))
    return cholesky(Symmetric(C + jitter * I)).L
end

"""
    rand([rng,] model::RiverModel, targets[, n])
    rand([rng,] fitted::RiverPosterior, targets[, n])
    rand([rng,] model::RiverModel, observations, targets[, n])

Draw true discharge (m³/s) jointly at all sites and times in `targets`.
Use a model for prior draws or a fitted model for posterior draws. Supplying
observations is equivalent to first calling [`condition`](@ref).

The result is a vector in [`predict`](@ref) order. With an explicit `n`, the
result is a matrix with one independent realisation per column, even for
`n = 1`. Pass a random number generator as the first argument for reproducibility.
Draws exclude measurement error, including when reusing observation times.
For singular covariances, sampling adds `1e-12` times the largest variance
to the diagonal. Repeated targets share a draw and deterministic values stay fixed.
"""
function Base.rand(rng::AbstractRNG, model::DischargeModel, targets::PredictionTargets, n::Integer)
    xs = target_points(targets)
    (isempty(xs) || iszero(n)) && return Matrix{Float64}(undef, length(xs), n)

    # Draw each physical site and time once, even if requested under multiple names.
    index = Dict{Tuple{Site,DateTime},Int}()
    points = Target[]
    rows = map(xs) do x
        get!(index, (x.site, only(x.time))) do
            push!(points, x)
            length(points)
        end
    end

    kernel, gp = river_gp(model)
    μ, C = AbstractGPs.mean_and_cov(gp, points)
    # Keep deterministic flows out of the factorisation. At noiseless gauges
    # cancellation can leave a tiny posterior variance of either sign.
    active = findall(eachindex(points)) do i
        x = points[i]
        tol = model isa RiverPosterior ? 32eps(Float64) * kernel(x, x) : 0.0
        abs(C[i, i]) > tol
    end
    if length(active) == length(points)
        draws = μ .+ discharge_factor(C) * randn(rng, length(points), n)
    else
        draws = repeat(μ, 1, n)
        if !isempty(active)
            draws[active, :] .+= discharge_factor(C[active, active]) * randn(rng, length(active), n)
        end
    end
    return length(points) == length(xs) ? draws : draws[rows, :]
end

Base.rand(rng::AbstractRNG, model::DischargeModel, targets::PredictionTargets) =
    vec(rand(rng, model, targets, 1))
Base.rand(model::DischargeModel, targets::PredictionTargets, n::Integer) =
    rand(default_rng(), model, targets, n)
Base.rand(model::DischargeModel, targets::PredictionTargets) =
    rand(default_rng(), model, targets)

Base.rand(rng::AbstractRNG, model::RiverModel, obs::AbstractVector{<:Observation}, targets::PredictionTargets, n::Integer) =
    rand(rng, condition(model, obs), targets, n)
Base.rand(rng::AbstractRNG, model::RiverModel, obs::AbstractVector{<:Observation}, targets::PredictionTargets) =
    rand(rng, condition(model, obs), targets)
Base.rand(model::RiverModel, obs::AbstractVector{<:Observation}, targets::PredictionTargets, n::Integer) =
    rand(default_rng(), model, obs, targets, n)
Base.rand(model::RiverModel, obs::AbstractVector{<:Observation}, targets::PredictionTargets) =
    rand(default_rng(), model, obs, targets)
