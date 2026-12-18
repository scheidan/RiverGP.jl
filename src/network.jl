"""
    Reach(id; to, length_km, routing)
    Reach(; id, to, length_km, routing)

Define a river reach with a unique ID and a finite, positive length in
kilometres. The upstream end is at kilometre zero and the downstream end
is at `length_km`. Set `to` to the ID of the next reach downstream, or use
`to=nothing` at an outlet. [`RiverModel`](@ref) checks these connections.

Choose [`FixedSpeed`](@ref), [`GammaRouting`](@ref), or [`AdvectionDiffusion`](@ref)
to describe how a discharge pulse travels along the reach.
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

function check_connections(reaches)
    # Check every branch, including those without gauges. Each completed
    # path already leads to an outlet.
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

"""
    Site(reach::Reach, km; name=nothing)
    Site(; reach, km, name=nothing)

Locate a point source, gauge, or prediction site on a [`Reach`](@ref). Measure `km`
along the channel from the upstream end of the reach. Both endpoints are valid.
A distance outside this range raises an `ArgumentError`.

`site.reach` stores the reach ID and `site.km` stores the distance in kilometres.
If you supply a string or symbol as `name`, `site.name` stores it as a string.
Sites with the same reach ID and distance compare equal and share a dictionary
key, regardless of their names.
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
function position(reaches::AbstractDict, site::Site)
    reach = get(reaches, site.reach, nothing)
    isnothing(reach) && throw(ArgumentError("unknown reach $(site.reach)"))
    return Site(reach, site.km; name=site.name)
end
