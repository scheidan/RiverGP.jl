abstract type RiverPoint end

"""
    Observation(site::Site, time, discharge, error_sd)
    Observation(; site, time, discharge, error_sd)

Record a discharge series at one gauge. Give equally long vectors of times
(elapsed hours) and discharges (m³/s), with finite entries. Each reading has
independent measurement error with the same standard deviation `error_sd` in
m³/s. Zero represents noiseless readings.

Pass a vector of observations to [`condition`](@ref). For example,
`Observation(bridge, [1.5, 2.0], [14.0, 15.0], 0.5)` records two readings.
"""
Base.@kwdef struct Observation <: RiverPoint
    site::Site
    time::Vector{Float64}
    discharge::Vector{Float64}
    error_sd::Float64
end

function Base.show(io::IO, obs::Observation)
    print(io, "Observation(", obs.site, ", time=", obs.time, " h, discharge=",
          obs.discharge, " m³/s, error_sd=", obs.error_sd, " m³/s)")
end

"""
    Target(site::Site, time)
    Target(; site, time)

Query true discharge at a site for a vector or range of finite times in hours
from the same origin as the observations.
"""
Base.@kwdef struct Target <: RiverPoint
    site::Site
    time::Vector{Float64}
end

"""
    Prediction(site::Site, time, mean, sd)
    Prediction(; site, time, mean, sd)

Posterior mean and standard deviation of true discharge in m³/s at a site and
time in hours. [`predict`](@ref) returns these objects in target order. The
`site` retains its name.
"""
Base.@kwdef struct Prediction <: RiverPoint
    site::Site
    time::Float64
    mean::Float64
    sd::Float64
end
