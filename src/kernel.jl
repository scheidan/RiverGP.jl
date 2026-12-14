# Materialize rows at the boundary. This also makes CSV rows independent of a
# reader's reusable buffer and lets us give the same errors for all table types.
function input_rows(table, label, columns)
    rows = Tables.rowtable(table)
    for (i, row) in enumerate(rows), col in columns
        hasproperty(row, col) || throw(ArgumentError("$label row $i is missing column $col"))
    end
    return rows
end

function index_rows(rows, label)
    for row in rows
        if ismissing(row.id) || isnothing(row.id)
            throw(ArgumentError("$label ID must be present"))
        end
    end
    result = Dict(row.id => row for row in rows)
    length(result) == length(rows) || throw(ArgumentError("$label IDs must be unique"))
    return result
end

function river_network(table)
    rows = input_rows(table, "reach", (:id, :to, :length_km, :routing))
    isempty(rows) && throw(ArgumentError("at least one reach is required"))
    normalized = map(rows) do r
        r.routing isa ReachRouting || throw(ArgumentError("invalid routing model on reach $(r.id)"))
        (; id=r.id, to=coalesce(r.to, nothing), km=positive_parameter(:length_km, r.length_km), routing=r.routing)
    end
    reaches = index_rows(normalized, "reach")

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
    return reaches
end

function position(reaches, x)
    reach = get(reaches, x.reach, nothing)
    isnothing(reach) && throw(ArgumentError("unknown reach $(x.reach)"))
    x.km isa Real && 0 <= x.km <= reach.km ||
        throw(ArgumentError("position $(x.km) on reach $(x.reach) must be in [0, $(reach.km)] km"))
    return (; reach=reach.id, km=Float64(x.km))
end

"""
    RiverKernel(reaches, sources; n_delays=32)
    k(a, b)

Construct the covariance kernel `k` for true discharge. Supply two
Tables.jl-compatible tables, such as vectors of named tuples.

- `reaches` has columns `id`, `to`, `length_km`, and `routing`. Give each reach
  a unique ID and a positive length. Set `to` to the next downstream reach ID,
  or to `nothing` or `missing` at an outlet. Paths must be free of cycles.
  Choose [`FixedSpeed`](@ref), [`GammaRouting`](@ref), or [`AdvectionDiffusion`](@ref)
  for each reach.
- `sources` has columns `reach`, `km`, and `kernel`. Each row is an independent
  flow source. Its KernelFunctions.jl temporal covariance takes times in hours
  and includes the source variance in (m³/s)².

Call `k(a, b)` with points such as `(reach=:main, km=2.0, hour=1.0)`.
`km` runs from zero at the upstream end to `length_km` at the downstream end.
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

function RiverKernel(reaches, sources; n_delays=32)
    n_delays isa Integer && n_delays > 0 || throw(ArgumentError("n_delays must be a positive integer"))
    network = river_network(reaches)
    rows = input_rows(sources, "source", (:reach, :km, :kernel))
    src = map(rows) do row
        row.kernel isa KernelFunctions.Kernel || throw(ArgumentError("source on $(row.reach) needs a temporal kernel"))
        merge(position(network, row), (; kernel=row.kernel))
    end
    cache = Dict{Tuple{keytype(network), Float64}, Vector{Vector{Float64}}}()
    return RiverKernel(network, src, n_delays, cache, ReentrantLock())
end

function delays_at(k::RiverKernel, x)
    site = position(k.reaches, x)
    # Routing depends on position alone. Cache the source responses once per
    # physical site so a new target can be queried after conditioning.
    lock(k.cache_lock) do
        get!(k.delays, (site.reach, site.km)) do
            [source_delays(source, site, k.reaches, k.n_delays) for source in k.sources]
        end
    end
end

function source_covariance(kernel, ta, tb, da, db)
    (isempty(da) || isempty(db)) && return 0.0
    # Each endpoint receives a weighted average of the same upstream process.
    # Both delay sums are needed even for covariance at one downstream site.
    return sum(kernel(ta - u, tb - v) for u in da, v in db) / (length(da) * length(db))
end

function (k::RiverKernel)(a, b)
    da, db = delays_at(k, a), delays_at(k, b)
    return sum(eachindex(k.sources); init=0.0) do i
        source_covariance(k.sources[i].kernel, a.hour, b.hour, da[i], db[i])
    end
end
