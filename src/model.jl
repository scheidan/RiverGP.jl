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
    RiverModel(reaches, sources; n_delay=32)
    RiverModel(; reaches, sources, n_delay=32)

Define a prior from a vector of reaches and a vector of sources. `n_delay` controls the resolution of
distributed travel times and must be a positive integer. Reach IDs must be unique,
and each downstream path must end at an outlet. Use `model[id]` to look up a
reach or iterate over the model to visit its reaches.

The prior mean sums all source means that reach the queried site, using the
same travel-time responses as the covariance. Conditioning builds the river
kernel on demand. To inspect the prior covariance directly, use `RiverKernel(model)`.

# Example

```julia
using RiverGP, KernelFunctions

main_reach = Reach(:main; to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))
sources = [Source(Site(main_reach, 0), 10.0, 4.0 * ExponentialKernel())]
model = RiverModel([main_reach], sources)
```
"""
struct RiverModel{R<:AbstractDict,S<:AbstractVector}
    reaches::R
    sources::S
    n_delay::Int

    function RiverModel(reaches::AbstractVector{<:Reach}, sources::AbstractVector{<:Source}; n_delay=32)
        n_delay isa Integer && n_delay > 0 || throw(ArgumentError("n_delay must be a positive integer"))
        by_id = Dict(r.id => r for r in reaches)
        length(by_id) == length(reaches) || throw(ArgumentError("reach IDs must be unique"))
        check_connections(by_id)
        src = [Source(position(by_id, s.site), s.mean, s.kernel) for s in sources]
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
