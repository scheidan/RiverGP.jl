# All three point types supply a validated site and time for covariance queries.
abstract type RiverPoint end

function finite_value(value, label)
    value isa Real || throw(ArgumentError("$label must be a finite number"))
    x = Float64(value)
    isfinite(x) || throw(ArgumentError("$label must be a finite number"))
    return x
end

function nonnegative_sd(value, label)
    sd = finite_value(value, label)
    sd >= 0 || throw(ArgumentError("$label must be nonnegative"))
    return sd
end

"""
    Observation(site::Site, time, discharge, error_sd)
    Observation(; site, time, discharge, error_sd)

Record a discharge measurement at `site` and `time`. Use elapsed hours from
the same origin as the source kernels and prediction targets. Both `time` and
`discharge` must be finite. Give the measurement-error standard deviation
`error_sd` in the same units as discharge (m³/s). It must be finite and
nonnegative. A value of zero represents a noiseless observation.

Pass a vector of observations to [`condition`](@ref). For example,
`Observation(bridge, 1.5, 14.0, 0.5)` records 14 m³/s at the bridge 1.5 hours
after the time origin, with a measurement standard deviation of 0.5 m³/s.
"""
struct Observation{S<:Site} <: RiverPoint
    site::S
    time::Float64
    discharge::Float64
    error_sd::Float64

    function Observation(site::Site, time, discharge, error_sd)
        t = finite_value(time, "observation time at $site")
        y = finite_value(discharge, "discharge at $site, time $t")
        new{typeof(site)}(site, t, y, nonnegative_sd(error_sd, "error_sd at $site"))
    end
end

Observation(; site, time, discharge, error_sd) = Observation(site, time, discharge, error_sd)

function Base.show(io::IO, obs::Observation)
    print(io, "Observation(", obs.site, ", time=", obs.time, " h, discharge=",
          obs.discharge, " m³/s, error_sd=", obs.error_sd, " m³/s)")
end

"""
    Target(site::Site, time)
    Target(; site, time)

Query true discharge at a site and a finite time in hours from the same origin
as the observations. Use targets with [`predict`](@ref) or [`RiverKernel`](@ref).
"""
struct Target{S<:Site} <: RiverPoint
    site::S
    time::Float64

    Target(site::Site, time) = new{typeof(site)}(site, finite_value(time, "target time"))
end

Target(; site, time) = Target(site, time)

"""
    Prediction(site::Site, time, mean, sd)
    Prediction(; site, time, mean, sd)

Posterior mean and standard deviation of true discharge in m³/s at a site and
time in hours. [`predict`](@ref) returns these objects in target order. The
`site` retains its name. Both estimates must be finite and `sd` nonnegative.
"""
struct Prediction{S<:Site} <: RiverPoint
    site::S
    time::Float64
    mean::Float64
    sd::Float64

    function Prediction(site::Site, time, mean, sd)
        new{typeof(site)}(site, finite_value(time, "prediction time"),
                          finite_value(mean, "prediction mean"), nonnegative_sd(sd, "prediction sd"))
    end
end

Prediction(; site, time, mean, sd) = Prediction(site, time, mean, sd)
