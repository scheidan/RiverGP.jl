abstract type RiverPoint end

"""
    Observation(site::Site, time, discharge, error_sd)
    Observation(; site, time, discharge, error_sd)

Record a series of discharge measurements at one gauge. Supply `time` (hours)
and `discharge` (m³/s) as vectors of the same length with finite entries.
The model assumes independent measurement errors across readings. The standard
deviation `error_sd` (m³/s) applies to every reading in the series. Set it to
zero for measurements without error.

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

Specify where and when to predict true discharge. Supply `time` as a vector
or range of finite times in hours, measured from the same starting point as
the observations. Use `Target(site, [t])` for a single time.
"""
Base.@kwdef struct Target <: RiverPoint
    site::Site
    time::Vector{Float64}
end

"""
    Prediction(site::Site, time, mean, sd)
    Prediction(; site, time, mean, sd)

Store the posterior mean (`mean`) and standard deviation (`sd`) of true discharge
at one site and time. Both are in m³/s. The standard deviation excludes
measurement error in a future gauge reading.

[`predict`](@ref) returns one prediction per requested time, in target order.
Each prediction records `time` in hours.
"""
Base.@kwdef struct Prediction <: RiverPoint
    site::Site
    time::Float64
    mean::Float64
    sd::Float64
end
