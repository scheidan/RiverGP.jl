"""
    RiverKernel(model::RiverModel)
    RiverKernel(reaches, sources; n_delay=32)
    RiverKernel(; reaches, sources, n_delay=32)
    k(a, b)

Construct the prior covariance kernel for true discharge. Use
`k = RiverKernel(model)` or supply vectors of [`Reach`](@ref) and [`Source`](@ref)
objects directly. The positive integer `n_delay` sets the number of delays
used to approximate a travel-time distribution.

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
    delays::C
    cache_lock::ReentrantLock
end

function RiverKernel(model::RiverModel)
    cache = Dict{Site, Vector{Vector{Float64}}}()
    return RiverKernel(copy(model.reaches), copy(model.sources), model.n_delay, cache, ReentrantLock())
end

RiverKernel(reaches, sources; n_delay=32) = RiverKernel(RiverModel(reaches, sources; n_delay))
RiverKernel(; reaches, sources, n_delay=32) = RiverKernel(reaches, sources; n_delay)

function delays_at(k::RiverKernel, x::RiverPoint)
    site = position(k.reaches, x.site)
    # Routing depends on position alone. Cache the source responses once per
    # physical site so a new target can be queried after conditioning.
    lock(k.cache_lock) do
        get!(k.delays, site) do
            [source_delays(source.site, site, k.reaches, k.n_delay) for source in k.sources]
        end
    end
end

function source_covariance(kernel, ta, tb, da, db)
    (isempty(da) || isempty(db)) && return 0.0
    # For path responses Gₐ and Gᵦ, integrate k(tₐ − u, tᵦ − v) dGₐ(u) dGᵦ(v).
    # The discrete responses give equal weight to every pair, even at the same site.
    return sum(kernel(ta - u, tb - v) for u in da, v in db) / (length(da) * length(db))
end

function (k::RiverKernel)(a::RiverPoint, b::RiverPoint)
    ta, tb = only(a.time), only(b.time)
    da, db = delays_at(k, a), delays_at(k, b)
    return sum(eachindex(k.sources); init=0.0) do i
        source_covariance(k.sources[i].kernel, ta, tb, da[i], db[i])
    end
end
