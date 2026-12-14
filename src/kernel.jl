# Resolve coordinates against this network even if a Site was created elsewhere.
# Flat input rows retain the named-tuple coordinate used by existing mean functions.
function position(network::RiverNetwork, row)
    flat = hasproperty(row, :reach) && hasproperty(row, :km)
    x = !flat && hasproperty(row, :site) ? row.site : row
    hasproperty(x, :reach) && hasproperty(x, :km) ||
        throw(ArgumentError("a river position requires a Site or reach and km fields"))
    reach = get(network.reaches, x.reach, nothing)
    isnothing(reach) && throw(ArgumentError("unknown reach $(x.reach)"))
    site = Site(reach, x.km; name=x isa Site ? x.name : nothing)
    return x isa Site ? site : (; site.reach, site.km)
end

"""
    RiverKernel(reaches, sources; n_delays=32)
    k(a, b)

Construct the covariance kernel `k` for true discharge.

- `reaches` is a [`RiverNetwork`](@ref) or a vector of [`Reach`](@ref) objects.
- `sources` is a vector of named tuples with fields `site` (a [`Site`](@ref))
  and `kernel`, or `reach`, `km`, and `kernel`. Each entry is an independent
  flow source. Its KernelFunctions.jl temporal covariance takes times in hours
  and includes the source variance in (m³/s)².

Call `k(a, b)` with points such as `(site=Site(main_reach, 2), hour=1.0)`
or `(reach=:main, km=2.0, hour=1.0)`.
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
    network = reaches isa RiverNetwork ? reaches : RiverNetwork(reaches)
    rows = input_rows(sources, "source", (:kernel,))
    src = map(rows) do row
        site = position(network, row)
        row.kernel isa KernelFunctions.Kernel || throw(ArgumentError("source on $(site.reach) needs a temporal kernel"))
        (; site, row.kernel)
    end
    cache = Dict{Tuple{keytype(network.reaches), Float64}, Vector{Vector{Float64}}}()
    return RiverKernel(network, src, n_delays, cache, ReentrantLock())
end

function delays_at(k::RiverKernel, x)
    site = position(k.reaches, x)
    # Routing depends on position alone. Cache the source responses once per
    # physical site so a new target can be queried after conditioning.
    lock(k.cache_lock) do
        get!(k.delays, (site.reach, site.km)) do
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

function (k::RiverKernel)(a, b)
    da, db = delays_at(k, a), delays_at(k, b)
    return sum(eachindex(k.sources); init=0.0) do i
        source_covariance(k.sources[i].kernel, a.hour, b.hour, da[i], db[i])
    end
end
