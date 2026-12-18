function routed_mean(source::Source, time, delays)
    isempty(delays) && return 0.0
    source.mean isa Real && return source.mean
    return sum(delay -> source.mean(time - delay), delays) / length(delays)
end

function prior_mean(kernel, x)
    delays = delays_at(kernel, x)
    time = only(x.time)
    inflow = sum(eachindex(delays); init=0.0) do i
        routed_mean(kernel.sources[i], time, delays[i])
    end
    total = Float64(inflow)
    isfinite(total) || throw(ArgumentError("mean discharge must be finite"))
    return total
end

"""
    RiverPosterior

A discharge model conditioned on gauge readings. Obtain it with
[`condition`](@ref) and pass it to [`predict`](@ref) to query new targets.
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

"""
    condition(model::RiverModel, observations::AbstractVector{<:Observation})

Fit the model to gauge series containing at least one reading in total. Each
[`Observation`](@ref) supplies its own sampling times, discharges, and scalar
measurement-error standard deviation. Errors are independent across readings.

Return a [`RiverPosterior`](@ref) for [`predict`](@ref). For a forecast, include
only observations available by the forecast issue time.
"""
function condition(model::RiverModel, observations::AbstractVector{<:Observation})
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

    # AbstractGPs takes variances and keeps the factorization for reuse.
    kernel = RiverKernel(model)
    prior = AbstractGPs.GP(x -> prior_mean(kernel, x), kernel)
    fx = prior(points, noise)
    return RiverPosterior(kernel, AbstractGPs.posterior(fx, discharge))
end

"""
    predict(posterior::RiverPosterior, targets)

Predict true discharge at a vector of [`Target`](@ref) objects. Use the same
time origin as the readings. You can also query the sites and times of existing
[`Observation`](@ref) or [`Prediction`](@ref) objects.

Return one [`Prediction`](@ref) per requested time, in target order and then
in the supplied time order within each target. Each contains
the target’s `site` and `time` and the posterior `mean` and `sd` in m³/s.
For the variance of a future independent gauge reading, add its measurement-error
variance to `sd^2`. The same posterior can be queried repeatedly.
"""
function predict(posterior::RiverPosterior, targets::AbstractVector{<:RiverPoint})
    xs = [Target(target.site, [t]) for target in targets for t in target.time]
    isempty(xs) && return Prediction[]
    kernel = posterior.kernel
    μ, v = AbstractGPs.mean_and_var(posterior.gp(xs, 0.0))
    return [Prediction(x.site, only(x.time), m, prediction_sd(kernel, x, variance))
            for (x, m, variance) in zip(xs, μ, v)]
end
