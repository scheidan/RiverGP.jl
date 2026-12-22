import KernelFunctions

# A point inflow has unit mass. A uniform inflow has mass equal to the
# contributing length in kilometres. Delays within a response have equal weight.
struct SourceResponse
    mass::Float64
    delays::Vector{Float64}
end

function source_response(source::PointSource, site, reaches, n)
    delays = source_delays(source.site, site, reaches, n)
    return SourceResponse(isempty(delays) ? 0.0 : 1.0, delays)
end

function source_response(source::DiffusiveSource, site, reaches, n)
    r = source.reach
    if site.reach == r.id
        site.km == 0 && return SourceResponse(0.0, Float64[])
        return SourceResponse(site.km, uniform_delays(r.routing, site.km, n))
    end

    # All entry locations share the path from the downstream end of r.
    downstream = source_delays(Site(r, r.length_km), site, reaches, n)
    isempty(downstream) && return SourceResponse(0.0, downstream)
    arrivals = uniform_delays(r.routing, r.length_km, n)
    return SourceResponse(r.length_km, combine_delays(arrivals, downstream, n))
end

"""
    RiverKernel(model::RiverModel)
    RiverKernel(reaches, sources; n_delay=32)
    RiverKernel(; reaches, sources, n_delay=32)
    k(a, b)

Construct the prior covariance kernel for true discharge. Use
`k = RiverKernel(model)` or supply the reaches and sources directly, as for
[`RiverModel`](@ref). The positive integer `n_delay` controls the resolution
of both travel times and entry locations for distributed inflows.

Call `k(a, b)` to get the covariance in (m³/s)² between two sites and times.
Each input must refer to a single time, as in `Target(site, [t])`.
`k(a, a)` gives the prior variance at `a`. The kernel excludes measurement
error.

To compute the covariance matrix for a vector of gauge series, create one
target per reading and pass the targets to `KernelFunctions.kernelmatrix`.

```julia
k = RiverKernel(model)
points = [Target(obs.site, [t]) for obs in readings for t in obs.time]
K = KernelFunctions.kernelmatrix(k, points)
```
"""
struct RiverKernel{R,S,C} <: KernelFunctions.Kernel
    reaches::R
    sources::S
    n_delay::Int
    responses::C
    cache_lock::ReentrantLock
end

function RiverKernel(model::RiverModel)
    cache = Dict{Site, Vector{SourceResponse}}()
    return RiverKernel(copy(model.reaches), copy(model.sources), model.n_delay, cache, ReentrantLock())
end

RiverKernel(reaches, sources; n_delay=32) = RiverKernel(RiverModel(reaches, sources; n_delay))
RiverKernel(; reaches, sources, n_delay=32) = RiverKernel(reaches, sources; n_delay)

function responses_at(k::RiverKernel, x::RiverPoint)
    site = position(k.reaches, x.site)
    # Routing depends on position alone. Cache the source responses once per
    # physical site so a new target can be queried after conditioning.
    lock(k.cache_lock) do
        get!(k.responses, site) do
            SourceResponse[source_response(s, site, k.reaches, k.n_delay) for s in k.sources]
        end
    end
end

function source_covariance(kernel, ta, tb, a::SourceResponse, b::SourceResponse)
    (iszero(a.mass) || iszero(b.mass)) && return 0.0
    # Every entry location samples the same process. Include all delay pairs,
    # even when evaluating the variance at one site.
    total = sum(kernel(ta - u, tb - v) for u in a.delays, v in b.delays)
    return a.mass * b.mass * total / (length(a.delays) * length(b.delays))
end

function (k::RiverKernel)(a::RiverPoint, b::RiverPoint)
    ta, tb = model_hours(a), model_hours(b)
    da, db = responses_at(k, a), responses_at(k, b)
    return sum(eachindex(k.sources); init=0.0) do i
        source_covariance(k.sources[i].kernel, ta, tb, da[i], db[i])
    end
end
