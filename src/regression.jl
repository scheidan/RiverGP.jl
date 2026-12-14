"""
    RiverModel(reaches, sources; mean_flow, n_delays=32)

Define a prior for river discharge. Supply the reach and source tables
described in [`RiverKernel`](@ref). `n_delays` controls the resolution of
distributed travel times and must be a positive integer.

`mean_flow` is required. Pass a constant discharge in m³/s, or a function
`mean_flow(site, hour)` that returns a finite discharge at each gauge and
target. The site has fields `reach` and `km`. To correct a hydrological
forecast, return modeled discharge from this function and pass observed
discharge to [`condition`](@ref).

# Example

```julia
using RiverGP, KernelFunctions

reaches = [(id=:main, to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))]
sources = [(reach=:main, km=0.0, kernel=4.0 * ExponentialKernel())]
model = RiverModel(reaches, sources; mean_flow=10.0)
```
"""
struct RiverModel{K<:RiverKernel,M}
    kernel::K
    mean_flow::M
end

function RiverModel(reaches, sources; mean_flow, n_delays=32)
    return RiverModel(RiverKernel(reaches, sources; n_delays), mean_flow)
end

function finite_value(value, label)
    value isa Real || throw(ArgumentError("$label must be a finite number"))
    x = Float64(value)
    isfinite(x) || throw(ArgumentError("$label must be a finite number"))
    return x
end

function prior_mean(model, x)
    f = model.mean_flow
    value = f isa Real ? f : f((; reach=x.reach, km=x.km), x.hour)
    return finite_value(value, "mean discharge at $x")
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
    condition(model::RiverModel, gauges, readings)

Update discharge estimates using gauge observations. Return a
[`RiverPosterior`](@ref) for use with [`predict`](@ref).

- `gauges` is a table with columns `id`, `reach`, `km`, and `error_sd`.
  Supply one row per unique gauge ID. `error_sd` is the nonnegative
  measurement-error standard deviation in m³/s. Errors are independent across readings.
- `readings` is a table with columns `gauge`, `hour`, and `discharge`.
  Supply at least one finite discharge in m³/s. Each row names a gauge ID
  and gives the elapsed hours from a common origin. Gauges may have different
  sampling times.

For a forecast, include only readings available by the forecast issue time.
"""
function condition(model::RiverModel, gauges, readings)
    gauge_rows = input_rows(gauges, "gauge", (:id, :reach, :km, :error_sd))
    stations = map(gauge_rows) do g
        site = position(model.kernel.reaches, g)
        sd = finite_value(g.error_sd, "error_sd at gauge $(g.id)")
        sd >= 0 || throw(ArgumentError("error_sd at gauge $(g.id) must be nonnegative"))
        (; id=g.id, site, variance=sd^2)
    end
    by_id = index_rows(stations, "gauge")
    rows = input_rows(readings, "reading", (:gauge, :hour, :discharge))
    isempty(rows) && throw(ArgumentError("at least one gauge reading is required"))
    observations = map(rows) do r
        g = get(by_id, r.gauge, nothing)
        isnothing(g) && throw(ArgumentError("reading refers to unknown gauge $(r.gauge)"))
        hour = finite_value(r.hour, "reading hour at $(r.gauge)")
        y = finite_value(r.discharge, "discharge at $(r.gauge), hour $hour")
        (; x=merge(g.site, (; hour)), y, g.variance)
    end

    # Noise is independent per reading, including repeated measurements at a
    # gauge. AbstractGPs takes variances and keeps the factorization for reuse.
    prior = AbstractGPs.GP(x -> prior_mean(model, x), model.kernel)
    fx = prior([o.x for o in observations], [o.variance for o in observations])
    return RiverPosterior(model, AbstractGPs.posterior(fx, [o.y for o in observations]))
end

"""
    predict(posterior::RiverPosterior, targets)

Predict true discharge using the fitted model returned by [`condition`](@ref).
`targets` is a table with columns `reach`, `km`, and `hour`. Use the same
time origin as the readings. Targets may lie at ungauged positions or at
future times.

Return a vector of named tuples in target order. Each row contains `reach`,
`km`, `hour`, `mean`, and `sd`. The last two fields are the posterior mean
and standard deviation of true discharge in m³/s. For the variance of a
future independent gauge reading, add its measurement-error variance to
`sd^2`. The same posterior can be queried repeatedly with different targets.
"""
function predict(posterior::RiverPosterior, targets)
    rows = input_rows(targets, "target", (:reach, :km, :hour))
    xs = map(rows) do row
        site = position(posterior.model.kernel.reaches, row)
        return merge(site, (; hour=finite_value(row.hour, "target hour")))
    end
    isempty(xs) && return NamedTuple[]
    μ, v = AbstractGPs.mean_and_var(posterior.gp(xs, 0.0))
    return [merge(x, (; mean=m, sd=prediction_sd(posterior.model.kernel, x, variance)))
            for (x, m, variance) in zip(xs, μ, v)]
end
