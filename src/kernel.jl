"""
    Source(site::Site, mean, kernel)
    Source(; site, mean=0.0, kernel)

Add an independent contribution to discharge at a [`Site`](@ref), such as a
headwater or lateral inflow. Give its mean inflow in m³/s as a finite number
or a function `mean(time)` defined at the upstream times used by routing.
`Source(site, kernel)` gives a zero-mean source. The KernelFunctions.jl kernel gives the temporal
covariance at that site. Its inputs are times in hours and its output is in
(m³/s)². For a unit-variance correlation kernel, multiply by the source variance.

For example, `Source(Site(upper, 0), 10.0, 4.0 * ExponentialKernel())` puts a source
with a mean of 10 m³/s and a standard deviation of 2 m³/s at the head of `upper`. Pass a vector of
sources to [`RiverModel`](@ref) or [`RiverKernel`](@ref).
"""
struct Source{S<:Site,M,K<:KernelFunctions.Kernel}
    site::S
    mean::M
    kernel::K

    function Source(site::Site, mean, kernel)
        kernel isa KernelFunctions.Kernel || throw(ArgumentError("source on $(site.reach) needs a temporal kernel"))
        if mean isa Real
            mean = Float64(mean)
            isfinite(mean) || throw(ArgumentError("source mean must be finite"))
        elseif !applicable(mean, 0.0)
            throw(ArgumentError("source mean at $site must be a number or a function of time"))
        end
        new{typeof(site),typeof(mean),typeof(kernel)}(site, mean, kernel)
    end
end

Source(site::Site, kernel) = Source(site, 0.0, kernel)
Source(; site, mean=0.0, kernel) = Source(site, mean, kernel)

Base.show(io::IO, source::Source) = print(io, "Source(", source.site, ", ", source.mean, ", ", source.kernel, ")")

"""
    RiverKernel(reaches, sources; n_delays=32)
    RiverKernel(; network, sources, n_delays=32)
    k(a, b)

Construct the covariance kernel `k` for true discharge.

- `reaches` is a [`RiverNetwork`](@ref) or a vector of [`Reach`](@ref) objects.
- `sources` is a vector of [`Source`](@ref) objects.

Call `k(a, b)` with two single-time inputs. For a covariance matrix over gauge
series, pass `[Target(obs.site, [t]) for obs in readings for t in obs.time]`
to `KernelFunctions.kernelmatrix` as its second argument.
The result is the covariance in (m³/s)² of the two true discharges. In
particular, `k(a, a)` is the prior variance at `a`. The kernel also works
with `KernelFunctions.kernelmatrix`.

`n_delays` must be a positive integer. Increase it to check the numerical
accuracy of predictions with distributed travel times.
"""
struct RiverKernel{R,S,C} <: KernelFunctions.Kernel
    reaches::R
    sources::S
    n_delays::Int
    delays::C
    cache_lock::ReentrantLock
end

function RiverKernel(reaches, sources::AbstractVector{<:Source}; n_delays=32)
    n_delays isa Integer && n_delays > 0 || throw(ArgumentError("n_delays must be a positive integer"))
    network = reaches isa RiverNetwork ? reaches : RiverNetwork(reaches)
    src = [Source(position(network, s.site), s.mean, s.kernel) for s in sources]
    cache = Dict{Site, Vector{Vector{Float64}}}()
    return RiverKernel(network, src, n_delays, cache, ReentrantLock())
end

RiverKernel(; network, sources, n_delays=32) = RiverKernel(network, sources; n_delays)

function delays_at(k::RiverKernel, x::RiverPoint)
    site = position(k.reaches, x.site)
    # Routing depends on position alone. Cache the source responses once per
    # physical site so a new target can be queried after conditioning.
    lock(k.cache_lock) do
        get!(k.delays, site) do
            [source_delays(source.site, site, k.reaches, k.n_delays) for source in k.sources]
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
