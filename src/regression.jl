"""
    RiverModel(reaches, sources; mean_flow=0.0, n_delays=32)
    RiverModel(; network, sources, mean_flow=0.0, n_delays=32)

Define a prior for river discharge. Supply the network and source inputs
described in [`RiverKernel`](@ref). `n_delays` controls the resolution of
distributed travel times and must be a positive integer.

The prior mean sums all source means that reach the queried site, using the
same travel-time responses as the covariance. The optional `mean_flow` adds a
baseline at the site, either a constant in m³/s or a function of `(site, time)`.
To correct a hydrological forecast that already includes the source flows,
use the forecast as `mean_flow`, zero-mean sources, and observed discharges.

# Example

```julia
using RiverGP, KernelFunctions

main_reach = Reach(:main; to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))
network = RiverNetwork([main_reach])
sources = [Source(Site(main_reach, 0), 10.0, 4.0 * ExponentialKernel())]
model = RiverModel(network, sources)
```
"""
struct RiverModel{K<:RiverKernel,M}
    kernel::K
    mean_flow::M
end

function RiverModel(reaches, sources; mean_flow=0.0, n_delays=32)
    return RiverModel(RiverKernel(reaches, sources; n_delays), mean_flow)
end

RiverModel(; network, sources, mean_flow=0.0, n_delays=32) = RiverModel(network, sources; mean_flow, n_delays)

function routed_mean(source::Source, time, delays)
    isempty(delays) && return 0.0
    source.mean isa Real && return source.mean
    total = sum(delays) do delay
        finite_value(source.mean(time - delay), "source mean at $(source.site), time $(time - delay)")
    end
    return total / length(delays)
end

function prior_mean(model, x)
    delays = delays_at(model.kernel, x)
    time = only(x.time)
    f = model.mean_flow
    value = f isa Real ? f : f(x.site, time)
    baseline = finite_value(value, "mean discharge at $x")
    inflow = sum(eachindex(delays); init=0.0) do i
        routed_mean(model.kernel.sources[i], time, delays[i])
    end
    return finite_value(baseline + inflow, "mean discharge at $x")
end

"""
    RiverPosterior

A discharge model conditioned on gauge readings. Obtain it with
[`condition`](@ref) and pass it to [`predict`](@ref) to query new targets.
"""
struct RiverPosterior{M,P}
    model::M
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
    points = site_times(observations)
    isempty(points) && throw(ArgumentError("at least one observation is required"))
    discharge = [y for obs in observations for y in obs.discharge]
    noise = [obs.error_sd^2 for obs in observations for _ in obs.time]

    # AbstractGPs takes variances and keeps the factorization for reuse.
    prior = AbstractGPs.GP(x -> prior_mean(model, x), model.kernel)
    fx = prior(points, noise)
    return RiverPosterior(model, AbstractGPs.posterior(fx, discharge))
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
    xs = site_times(targets)
    isempty(xs) && return Prediction[]
    kernel = posterior.model.kernel
    μ, v = AbstractGPs.mean_and_var(posterior.gp(xs, 0.0))
    return [Prediction(x.site, only(x.time), m, prediction_sd(kernel, x, variance))
            for (x, m, variance) in zip(xs, μ, v)]
end
