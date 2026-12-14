"""
    RiverModel(reaches, sources; mean_flow, n_delays=32)

Define a prior for river discharge. Supply the network and source inputs
described in [`RiverKernel`](@ref). `n_delays` controls the resolution of
distributed travel times and must be a positive integer.

`mean_flow` is required. Pass a constant discharge in m³/s, or a function
`mean_flow(site, hour)` that returns a finite discharge at each gauge and
target. A `site` field passes a [`Site`](@ref) to this function. Separate
`reach` and `km` fields pass a named tuple with those fields. To correct a hydrological
forecast, return modeled discharge from this function and pass observed
discharge to [`condition`](@ref).

# Example

```julia
using RiverGP, KernelFunctions

main_reach = Reach(:main; to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))
network = RiverNetwork([main_reach])
sources = [(site=Site(main_reach, 0), kernel=4.0 * ExponentialKernel())]
model = RiverModel(network, sources; mean_flow=10.0)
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
    value = f isa Real ? f : f(x.site, x.hour)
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

coordinates(site) = (site.reach, site.km)

function reading_station(row, network, stations, by_site, by_id)
    if hasproperty(row, :gauge)
        station = get(by_id, row.gauge, nothing)
        isnothing(station) && throw(ArgumentError("reading refers to unknown gauge $(row.gauge)"))
        if hasproperty(row, :site) || (hasproperty(row, :reach) && hasproperty(row, :km))
            coordinates(position(network, row)) == coordinates(station.site) ||
                throw(ArgumentError("reading site does not match gauge $(row.gauge)"))
        end
        return station
    end
    site = position(network, row)
    i = get(by_site, coordinates(site), nothing)
    isnothing(i) && throw(ArgumentError("no gauge registered at $site"))
    iszero(i) && throw(ArgumentError("multiple gauges at $site; identify the instrument with its gauge ID"))
    return stations[i]
end

"""
    condition(model::RiverModel, gauges, readings)

Update discharge estimates using gauge observations. Return a
[`RiverPosterior`](@ref) for use with [`predict`](@ref).

- `gauges` is a vector of named tuples with fields `site` and `error_sd`.
  Supply a [`Site`](@ref) and its nonnegative measurement-error standard
  deviation in m³/s. Measurement errors are independent across readings.
- `readings` is a vector of named tuples with fields `site`, `hour`, and
  `discharge`. Each site must match a gauge by reach and kilometre. Supply
  at least one finite discharge in m³/s and use a common time origin.
  Gauges may have different sampling times.

Separate `reach` and `km` fields can specify the coordinates in either input.
When multiple gauges share coordinates, give each instrument a unique `id`
and use `gauge=id` in its readings to select the correct measurement error.

For a forecast, include only readings available by the forecast issue time.
"""
function condition(model::RiverModel, gauges, readings)
    gauge_rows = input_rows(gauges, "gauge", (:error_sd,))
    stations = map(gauge_rows) do g
        site = position(model.kernel.reaches, g)
        sd = finite_value(g.error_sd, "error_sd at $site")
        sd >= 0 || throw(ArgumentError("error_sd at $site must be nonnegative"))
        merge(g, (; site, variance=sd^2))
    end
    by_id = index_rows(filter(g -> hasproperty(g, :id), stations), "gauge")
    # Keep an ambiguous location in the index so ID-based readings still work
    # for co-located instruments with different measurement errors.
    by_site = Dict{Tuple,Int}()
    for (i, station) in pairs(stations)
        key = coordinates(station.site)
        by_site[key] = haskey(by_site, key) ? 0 : i
    end

    rows = input_rows(readings, "reading", (:hour, :discharge))
    isempty(rows) && throw(ArgumentError("at least one gauge reading is required"))
    observations = map(rows) do r
        g = reading_station(r, model.kernel.reaches, stations, by_site, by_id)
        hour = finite_value(r.hour, "reading hour at $(g.site)")
        y = finite_value(r.discharge, "discharge at $(g.site), hour $hour")
        (; x=(; g.site, hour), y, g.variance)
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
`targets` is a vector of named tuples with fields `site` and `hour`, or `reach`, `km`, and `hour`. Use the same
time origin as the readings. Targets may lie at ungauged positions or at
future times.

Return a vector of named tuples in target order. Each row contains `reach`,
`km`, `hour`, `mean`, and `sd`. The last two fields are the posterior mean
and standard deviation of true discharge in m³/s. For the variance of a
future independent gauge reading, add its measurement-error variance to
`sd^2`. The same posterior can be queried repeatedly with different targets.
"""
function predict(posterior::RiverPosterior, targets)
    rows = input_rows(targets, "target", (:hour,))
    xs = map(rows) do row
        site = position(posterior.model.kernel.reaches, row)
        return (; site, hour=finite_value(row.hour, "target hour"))
    end
    isempty(xs) && return NamedTuple[]
    μ, v = AbstractGPs.mean_and_var(posterior.gp(xs, 0.0))
    return [(; x.site.reach, x.site.km, x.hour, mean=m, sd=prediction_sd(posterior.model.kernel, x, variance))
            for (x, m, variance) in zip(xs, μ, v)]
end
