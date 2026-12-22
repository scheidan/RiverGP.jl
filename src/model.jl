abstract type AbstractSource end

function source_mean(mean::Real)
    value = Float64(mean)
    isfinite(value) || throw(ArgumentError("source mean must be finite"))
    return value
end

function source_mean(f)
    # Callable structs need not subtype Function. Check without evaluating f.
    applicable(f, 0.0) || throw(MethodError(f, (0.0,)))
    return f
end

"""
    PointSource(site::Site, mean, kernel)
    PointSource(site::Site, kernel)
    PointSource(; site, mean=0.0, kernel)

Define an independent inflow at a [`Site`](@ref), either at the start of a
reach or along its length. Supply the mean inflow in m³/s as a finite number
or a function of time in hours. Routing can evaluate this function at times
before the first gauge reading. If you omit `mean`, it defaults to zero.

The KernelFunctions.jl kernel takes two times in hours and returns the
covariance of the inflow at those times in (m³/s)². To scale a unit-variance
kernel, multiply it by the variance of the inflow.

For example, `PointSource(Site(upper, 0), 10.0, 4.0 * ExponentialKernel())` defines
an inflow with a mean of 10 m³/s and a standard deviation of 2 m³/s at the
upstream end of `upper`. Pass a vector of sources to [`RiverModel`](@ref) or
[`RiverKernel`](@ref).
"""
struct PointSource{S<:Site,M,K<:KernelFunctions.Kernel} <: AbstractSource
    site::S
    mean::M
    kernel::K

    function PointSource(site::Site, mean, kernel::KernelFunctions.Kernel)
        mean = source_mean(mean)
        new{typeof(site),typeof(mean),typeof(kernel)}(site, mean, kernel)
    end
end

PointSource(site::Site, kernel::KernelFunctions.Kernel) = PointSource(site, 0.0, kernel)
PointSource(; site, mean=0.0, kernel) = PointSource(site, mean, kernel)

Base.show(io::IO, source::PointSource) = print(io, "PointSource(", source.site, ", ", source.mean, ", ", source.kernel, ")")

"""
    DiffusiveSource(reach::Reach, mean, kernel)
    DiffusiveSource(reach::Reach, kernel)
    DiffusiveSource(; reach, mean=0.0, kernel)

Define a lateral inflow distributed uniformly along a [`Reach`](@ref). Every
kilometre receives the same realisation of one temporal Gaussian process.
Different sources are independent.

Supply the mean inflow per kilometre in m³/s/km as a finite number or a
function of time in hours. The KernelFunctions.jl kernel gives the temporal
covariance of this rate in (m³/s/km)². Omitting the mean sets it to zero.

At a site `x` kilometres along the reach, water enters over the first `x`
kilometres. Each contribution travels from its entry point to the site.
Downstream reaches receive the contribution of the full source reach.
For example, a constant mean of 0.5 m³/s/km adds 2 m³/s at kilometre 4.
"""
struct DiffusiveSource{R<:Reach,M,K<:KernelFunctions.Kernel} <: AbstractSource
    reach::R
    mean::M
    kernel::K

    function DiffusiveSource(reach::Reach, mean, kernel::KernelFunctions.Kernel)
        mean = source_mean(mean)
        new{typeof(reach),typeof(mean),typeof(kernel)}(reach, mean, kernel)
    end
end

DiffusiveSource(reach::Reach, kernel::KernelFunctions.Kernel) = DiffusiveSource(reach, 0.0, kernel)
DiffusiveSource(; reach, mean=0.0, kernel) = DiffusiveSource(reach, mean, kernel)

Base.show(io::IO, s::DiffusiveSource) = print(io, "DiffusiveSource(", s.reach, ", ", s.mean, ", ", s.kernel, ")")

model_source(reaches, s::PointSource) = PointSource(position(reaches, s.site), s.mean, s.kernel)

function model_source(reaches, s::DiffusiveSource)
    reach = get(reaches, s.reach.id, nothing)
    isnothing(reach) && throw(ArgumentError("unknown reach $(s.reach.id)"))
    return DiffusiveSource(reach, s.mean, s.kernel)
end

"""
    RiverModel(reaches, sources; n_delay=32)
    RiverModel(; reaches, sources, n_delay=32)

Define a Gaussian process prior for discharge from a vector of [`Reach`](@ref)
objects and a vector of [`PointSource`](@ref) or [`DiffusiveSource`](@ref) objects.
Both types can occur in the same vector. Each reach must have a unique
ID and each downstream path must end at an outlet. Use `model[id]` to look up
a reach or iterate over `model` to visit all reaches.

Source mean functions and kernels receive fractional hours since the Unix epoch.

At each site, the prior mean is the sum of the mean inflows that reach it.
The model uses the same travel times to calculate the mean and the covariance.
The positive integer `n_delay` sets the number of delays used to approximate
a travel-time distribution. For a diffusive source it also sets the number of
intervals used to integrate over the contributing length. Increase it to
check how sensitive predictions are to these approximations.

[`condition`](@ref) builds the covariance kernel when you supply gauge readings.
Use `RiverKernel(model)` to inspect the prior covariance directly.

# Example

```julia
using RiverGP, KernelFunctions

main_reach = Reach(:main; to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))
sources = [PointSource(Site(main_reach, 0), 10.0, 4.0 * ExponentialKernel())]
model = RiverModel([main_reach], sources)
```
"""
struct RiverModel{R<:AbstractDict,S<:AbstractVector}
    reaches::R
    sources::S
    n_delay::Int

    function RiverModel(reaches::AbstractVector{<:Reach}, sources::AbstractVector{<:AbstractSource}; n_delay::Integer=32)
        n_delay > 0 || throw(ArgumentError("n_delay must be positive"))
        by_id = Dict(r.id => r for r in reaches)
        length(by_id) == length(reaches) || throw(ArgumentError("reach IDs must be unique"))
        check_connections(by_id)
        src = [model_source(by_id, s) for s in sources]
        new{typeof(by_id),typeof(src)}(by_id, src, Int(n_delay))
    end
end

RiverModel(; reaches, sources, n_delay=32) = RiverModel(reaches, sources; n_delay)

Base.getindex(model::RiverModel, id) = model.reaches[id]
Base.length(model::RiverModel) = length(model.reaches)
Base.iterate(model::RiverModel, state...) = iterate(values(model.reaches), state...)
Base.eltype(::Type{<:RiverModel{R}}) where {R} = valtype(R)

function Base.show(io::IO, model::RiverModel)
    n = length(model)
    outlets = count(r -> isnothing(r.to), model)
    print(io, "RiverModel(", n, n == 1 ? " reach, " : " reaches, ",
          outlets, outlets == 1 ? " outlet)" : " outlets)")
end

function Base.show(io::IO, ::MIME"text/plain", model::RiverModel)
    show(io, model)
    limit = get(io, :limit, false) ? max(0, displaysize(io)[1] - 4) : length(model)
    for r in Iterators.take(model, limit)
        print(io, "\n  ", r)
    end
    length(model) > limit && print(io, "\n  …")
end
