"""
    RiverKernel(model::RiverModel)
    RiverKernel(reaches, sources; n_delay=32)
    RiverKernel(; reaches, sources, n_delay=32)
    k(a, b)

Construct the covariance kernel `k` for true discharge.

- `reaches` is a vector of [`Reach`](@ref) objects.
- `sources` is a vector of [`Source`](@ref) objects.

Call `k(a, b)` with two single-time inputs. For a covariance matrix over gauge
series, pass `[Target(obs.site, [t]) for obs in readings for t in obs.time]`
to `KernelFunctions.kernelmatrix` as its second argument.
The result is the covariance in (m³/s)² of the two true discharges. In
particular, `k(a, a)` is the prior variance at `a`. The kernel also works
with `KernelFunctions.kernelmatrix`.

`n_delay` must be a positive integer. Increase it to check the numerical
accuracy of predictions with distributed travel times.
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
    # Each endpoint receives a weighted average of the same upstream process.
    # Both delay sums are needed even for covariance at one downstream site.
    return sum(kernel(ta - u, tb - v) for u in da, v in db) / (length(da) * length(db))
end

function (k::RiverKernel)(a::RiverPoint, b::RiverPoint)
    ta, tb = only(a.time), only(b.time)
    da, db = delays_at(k, a), delays_at(k, b)
    return sum(eachindex(k.sources); init=0.0) do i
        source_covariance(k.sources[i].kernel, ta, tb, da[i], db[i])
    end
end
