using Dates: DateTime, datetime2unix

abstract type RiverPoint end

"""
    Observation(site::Site, time, discharge, error_sd)
    Observation(; site, time, discharge, error_sd)

Record a series of discharge measurements at one gauge. Supply `time` as a
vector or range of `DateTime` timestamps. Supply one `discharge` value
(m³/s) per time.
The model assumes independent measurement errors across readings. The standard
deviation `error_sd` (m³/s) applies to every reading in the series. Set it to
zero for measurements without error.

Pass a vector of observations to [`condition`](@ref). For example,
`Observation(bridge, [t, t + Minute(30)], [14.0, 15.0], 0.5)` records two readings.
"""
Base.@kwdef struct Observation <: RiverPoint
    site::Site
    time::Vector{DateTime}
    discharge::Vector{Float64}
    error_sd::Float64
end

function Base.show(io::IO, obs::Observation)
    print(io, "Observation(", obs.site, ", time=", obs.time, ", discharge=",
          obs.discharge, " m³/s, error_sd=", obs.error_sd, " m³/s)")
end

"""
    Target(site::Site, time)
    Target(; site, time)

Specify where and when to predict true discharge. Supply `time` as a vector
or range of `DateTime` timestamps. Use `Target(site, [t])` for a single time.
"""
Base.@kwdef struct Target <: RiverPoint
    site::Site
    time::Vector{DateTime}
end

"""
    Prediction(site::Site, time, mean, sd)
    Prediction(; site, time, mean, sd)

Store the prior or posterior mean (`mean`) and standard deviation (`sd`) of true discharge
at one site and time. Both are in m³/s. The standard deviation excludes
measurement error in a future gauge reading.

[`predict`](@ref) returns one prediction per requested time, in target order.
Each prediction preserves the requested `DateTime`.
"""
Base.@kwdef struct Prediction <: RiverPoint
    site::Site
    time::DateTime
    mean::Float64
    sd::Float64
end

# A prediction stores a single timestamp.
point_times(x::RiverPoint) = x.time
point_times(x::Prediction) = (x.time,)

# Source functions and routing delays share the same unit.
model_hours(x::RiverPoint) = datetime2unix(only(point_times(x))) / 3600
