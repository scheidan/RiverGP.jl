"""
    Reach(id; to, length_km, routing)
    Reach(; id, to, length_km, routing)

A channel segment directed from kilometre zero at its head to `length_km`
at its downstream end. Supply a finite, positive length in kilometres and a
[`FixedSpeed`](@ref), [`GammaRouting`](@ref), or [`AdvectionDiffusion`](@ref)
routing model. Give the next reach's ID as `to`, or `nothing` at an outlet.
A [`RiverNetwork`](@ref) checks the connections between reaches.
"""
struct Reach{I,T}
    id::I
    to::T
    length_km::Float64
    routing::ReachRouting

    function Reach(id; to, length_km, routing)
        (ismissing(id) || isnothing(id)) && throw(ArgumentError("reach ID must be present"))
        routing isa ReachRouting || throw(ArgumentError("invalid routing model on reach $id"))
        downstream = coalesce(to, nothing)
        new{typeof(id),typeof(downstream)}(id, downstream, positive_parameter(:length_km, length_km), routing)
    end
end

Reach(; id, to, length_km, routing) = Reach(id; to, length_km, routing)

function Base.show(io::IO, r::Reach)
    print(io, "Reach(", repr(r.id), " → ", isnothing(r.to) ? "outlet" : repr(r.to),
          ", ", r.length_km, " km, ", r.routing, ")")
end

"""
    RiverNetwork(reaches)
    RiverNetwork(; reaches)

Connect a vector of [`Reach`](@ref) objects. At least one reach is required.
IDs must be unique, and every downstream path must end at an outlet.
Tributaries can join and the network may have several outlets.

Use `network[id]` to look up a reach, or iterate over the reaches in a network.
"""
struct RiverNetwork{D<:AbstractDict}
    reaches::D

    function RiverNetwork(rows::AbstractVector{<:Reach})
        isempty(rows) && throw(ArgumentError("at least one reach is required"))
        reaches = Dict(r.id => r for r in rows)
        length(reaches) == length(rows) || throw(ArgumentError("reach IDs must be unique"))
        check_connections(reaches)
        new{typeof(reaches)}(reaches)
    end
end

RiverNetwork(; reaches) = RiverNetwork(reaches)

function check_connections(reaches)
    # Check every branch, including those without gauges. Each completed
    # path already leads to an outlet, so later walks can stop on meeting it.
    checked = Set{keytype(reaches)}()
    for start in keys(reaches)
        path = Set{keytype(reaches)}()
        id = start
        while !isnothing(id) && !(id in checked)
            id in path && throw(ArgumentError("cycle in river network at reach $id"))
            haskey(reaches, id) || throw(ArgumentError("unknown downstream reach $id on path from $start"))
            push!(path, id)
            id = reaches[id].to
        end
        union!(checked, path)
    end
end

Base.getindex(network::RiverNetwork, id) = network.reaches[id]
Base.length(network::RiverNetwork) = length(network.reaches)
Base.iterate(network::RiverNetwork, state...) = iterate(values(network.reaches), state...)
Base.eltype(::Type{RiverNetwork{D}}) where {D} = valtype(D)

function Base.show(io::IO, network::RiverNetwork)
    n = length(network)
    outlets = count(r -> isnothing(r.to), network)
    print(io, "RiverNetwork(", n, n == 1 ? " reach, " : " reaches, ",
          outlets, outlets == 1 ? " outlet)" : " outlets)")
end

function Base.show(io::IO, ::MIME"text/plain", network::RiverNetwork)
    show(io, network)
    limit = get(io, :limit, false) ? max(0, displaysize(io)[1] - 4) : length(network)
    for r in Iterators.take(network, limit)
        print(io, "\n  ", r)
    end
    length(network) > limit && print(io, "\n  …")
end

"""
    Site(reach::Reach, km; name=nothing)
    Site(; reach, km, name=nothing)

Locate a source, reading, or target `km` kilometres downstream of the reach
head. Both endpoints are valid. A coordinate outside the reach raises an
`ArgumentError`. The fields `reach` and `km` give the reach ID and distance.
An optional string or symbol supplies a display label, stored as a string in
`site.name`. Sites at the same coordinates compare equal and share a dictionary
key regardless of their names.
"""
struct Site{I}
    reach::I
    km::Float64
    name::Union{String,Nothing}

    function Site(r::Reach, km; name::Union{AbstractString,Symbol,Nothing}=nothing)
        km isa Real && 0 <= km <= r.length_km ||
            throw(ArgumentError("position $km on reach $(r.id) must be in [0, $(r.length_km)] km"))
        label = isnothing(name) ? nothing : String(name)
        new{typeof(r.id)}(r.id, iszero(km) ? 0.0 : Float64(km), label)
    end
end

Site(; reach, km, name=nothing) = Site(reach, km; name)

Base.:(==)(a::Site, b::Site) = a.reach == b.reach && a.km == b.km
Base.isequal(a::Site, b::Site) = isequal(a.reach, b.reach) && isequal(a.km, b.km)
Base.hash(s::Site, h::UInt) = hash((s.reach, s.km), h)
function Base.show(io::IO, s::Site)
    print(io, "Site(", repr(s.reach), ", ", s.km, " km")
    isnothing(s.name) || print(io, ", name=", repr(s.name))
    print(io, ")")
end


# A site may have been created on a reach from another network.
function position(network::RiverNetwork, site::Site)
    reach = get(network.reaches, site.reach, nothing)
    isnothing(reach) && throw(ArgumentError("unknown reach $(site.reach)"))
    return Site(reach, site.km; name=site.name)
end
