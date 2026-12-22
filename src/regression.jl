import AbstractGPs
import Distributions: logpdf

routed_mean(mean::Real, time, response::SourceResponse) = response.mass * mean

function routed_mean(mean, time, response::SourceResponse)
    iszero(response.mass) && return 0.0
    # Approximate ∫ μ(t − u) dG(u) with the same equally weighted delays as the covariance.
    delays = response.delays
    return response.mass * sum(delay -> mean(time - delay), delays) / length(delays)
end

function prior_mean(kernel, x)
    responses = responses_at(kernel, x)
    time = model_hours(x)
    inflow = sum(eachindex(responses); init=0.0) do i
        routed_mean(kernel.sources[i].mean, time, responses[i])
    end
    return Float64(inflow)
end

"""
    RiverPosterior

A discharge model conditioned on gauge readings. [`condition`](@ref) returns
this model. Pass it to [`predict`](@ref) to estimate discharge at new sites
and times. The `kernel` field holds the prior covariance kernel.
"""
struct RiverPosterior{K<:RiverKernel,P}
    kernel::K
    gp::P
end

const DischargeModel = Union{RiverModel,RiverPosterior}
const PredictionTargets = Union{RiverPoint,AbstractVector{<:RiverPoint}}

function river_gp(model::RiverModel)
    kernel = RiverKernel(model)
    return kernel, AbstractGPs.GP(x -> prior_mean(kernel, x), kernel)
end
river_gp(fitted::RiverPosterior) = (fitted.kernel, fitted.gp)

target_points(target::RiverPoint) = target_points((target,))
target_points(targets) = [Target(x.site, [t]) for x in targets for t in point_times(x)]

function prediction_sd(kernel, x, variance)
    # At a noiseless observation, subtracting the explained variance from the
    # prior variance can round slightly below zero. Scale the tolerance to that
    # site's variance so a genuinely inconsistent covariance still raises an error.
    if variance < 0 && -variance <= sqrt(eps(Float64)) * kernel(x, x)
        return 0.0
    end
    return sqrt(variance)
end

function observation_gp(model, observations)
    # Series can be edited after construction. Check each gauge before flattening
    # so readings from different gauges cannot become misaligned.
    for obs in observations
        length(obs.time) == length(obs.discharge) || throw(ArgumentError("time and discharge at $(obs.site) must have the same length"))
    end
    points = target_points(observations)
    isempty(points) && throw(ArgumentError("at least one observation is required"))
    discharge = [y for obs in observations for y in obs.discharge]
    noise = [obs.error_sd^2 for obs in observations for _ in obs.time]

    kernel, prior = river_gp(model)
    return kernel, prior(points, noise), discharge
end

"""
    logpdf(model::RiverModel, observations::AbstractVector{<:Observation})

Return the natural logarithm of the joint probability density of all gauge
readings under `model`. This marginal likelihood integrates over the unknown
true discharge and includes independent measurement errors with variance
`error_sd^2` for each reading.

Supply the same vector of [`Observation`](@ref) objects as for [`condition`](@ref),
with at least one reading. The observation covariance must be positive definite.
For example, duplicate readings with zero measurement error can make it singular.
"""
function logpdf(model::RiverModel, observations::AbstractVector{<:Observation})
    _, fx, discharge = observation_gp(model, observations)
    return AbstractGPs.logpdf(fx, discharge)
end

"""
    condition(model::RiverModel, observations::AbstractVector{<:Observation})

Update the model with gauge readings and return a [`RiverPosterior`](@ref)
for use with [`predict`](@ref). The routing and covariance parameters stay fixed.

Supply a vector of [`Observation`](@ref) objects with at least one reading
in total. Each series can have its own sampling times and standard deviation
for measurement error. The model assumes independent errors across readings.
For a forecast, include only readings available when you issue it.
"""
function condition(model::RiverModel, observations::AbstractVector{<:Observation})
    kernel, fx, discharge = observation_gp(model, observations)
    return RiverPosterior(kernel, AbstractGPs.posterior(fx, discharge))
end

"""
    predict(model::RiverModel, targets)
    predict(fitted::RiverPosterior, targets)
    predict(model::RiverModel, observations, targets)

Predict true discharge under the prior (`model`) or posterior (`fitted`).
The three-argument form is equivalent to `predict(condition(model, observations), targets)`.

Pass a single [`Target`](@ref) or a vector of targets with `DateTime` timestamps.
You can also pass a vector of [`Observation`](@ref) or [`Prediction`](@ref)
objects to reuse their sites and times. You can call `predict` repeatedly
with the same posterior.

The result is a vector with one [`Prediction`](@ref) per requested time.
It preserves the order of the targets and the order of times within each
target. Each prediction `p` records the site, time, mean (`p.mean`),
and standard deviation (`p.sd`).

For a future gauge reading with independent measurement error, the predicted
standard deviation is `sqrt(p.sd^2 + error_sd^2)` in m³/s.
"""
function predict(model::DischargeModel, targets::PredictionTargets)
    xs = target_points(targets)
    isempty(xs) && return Prediction[]
    kernel, gp = river_gp(model)
    μ, v = AbstractGPs.mean_and_var(gp, xs)
    return [Prediction(x.site, only(x.time), m, prediction_sd(kernel, x, variance))
            for (x, m, variance) in zip(xs, μ, v)]
end

predict(model::RiverModel, observations::AbstractVector{<:Observation}, targets::PredictionTargets) =
    predict(condition(model, observations), targets)
