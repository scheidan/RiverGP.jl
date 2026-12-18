function routed_mean(source::AbstractSource, time, response::SourceResponse)
    iszero(response.mass) && return 0.0
    source.mean isa Real && return response.mass * source.mean
    # Approximate ∫ μ(t − u) dG(u) with the same equally weighted delays as the covariance.
    delays = response.delays
    return response.mass * sum(delay -> source.mean(time - delay), delays) / length(delays)
end

function prior_mean(kernel, x)
    responses = responses_at(kernel, x)
    time = only(x.time)
    inflow = sum(eachindex(responses); init=0.0) do i
        routed_mean(kernel.sources[i], time, responses[i])
    end
    total = Float64(inflow)
    isfinite(total) || throw(ArgumentError("mean discharge must be finite"))
    return total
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
        all(isfinite, obs.discharge) || throw(ArgumentError("discharge at $(obs.site) must be finite"))
    end
    points = [Target(obs.site, [t]) for obs in observations for t in obs.time]
    isempty(points) && throw(ArgumentError("at least one observation is required"))
    discharge = [y for obs in observations for y in obs.discharge]
    noise = [obs.error_sd^2 for obs in observations for _ in obs.time]

    kernel = RiverKernel(model)
    prior = AbstractGPs.GP(x -> prior_mean(kernel, x), kernel)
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
    predict(posterior::RiverPosterior, targets::AbstractVector{<:RiverPoint})

Predict true discharge at the sites and times in a vector of [`Target`](@ref)
objects. Measure time in hours from the same starting point as the readings.
You can also pass a vector of [`Observation`](@ref) or [`Prediction`](@ref)
objects to reuse their sites and times. You can call `predict` repeatedly
with the same posterior.

The result is a vector with one [`Prediction`](@ref) per requested time.
It preserves the order of the targets and the order of times within each
target. Each prediction `p` records the site, time, posterior mean (`p.mean`),
and posterior standard deviation (`p.sd`).

For a future gauge reading with independent measurement error, the predicted
standard deviation is `sqrt(p.sd^2 + error_sd^2)` in m³/s.
"""
function predict(posterior::RiverPosterior, targets::AbstractVector{<:RiverPoint})
    xs = [Target(target.site, [t]) for target in targets for t in target.time]
    isempty(xs) && return Prediction[]
    kernel = posterior.kernel
    μ, v = AbstractGPs.mean_and_var(posterior.gp(xs, 0.0))
    return [Prediction(x.site, only(x.time), m, prediction_sd(kernel, x, variance))
            for (x, m, variance) in zip(xs, μ, v)]
end
