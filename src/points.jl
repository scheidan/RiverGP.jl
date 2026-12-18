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

# Scalar inputs are shorthand for a one-reading series.
finite_series(values::AbstractVector, label) = Float64[finite_value(v, label) for v in values]
finite_series(value, label) = [finite_value(value, label)]

"""
    Observation(site::Site, time, discharge, error_sd)
    Observation(; site, time, discharge, error_sd)

Record a discharge series at one gauge. Give equally long vectors of times
(elapsed hours) and discharges (m³/s), with finite entries. Each reading has
independent measurement error with the same standard deviation `error_sd` in
m³/s. Zero represents noiseless readings.

Pass a vector of observations to [`condition`](@ref). For example,
`Observation(bridge, [1.5, 2.0], [14.0, 15.0], 0.5)` records two readings.
A scalar time and discharge are shorthand for one reading.
"""
struct Observation{S<:Site} <: RiverPoint
    site::S
    time::Vector{Float64}
    discharge::Vector{Float64}
    error_sd::Float64

    function Observation(site::Site, time, discharge, error_sd)
        t = finite_series(time, "observation time at $site")
        y = finite_series(discharge, "discharge at $site")
        length(t) == length(y) || throw(ArgumentError("time and discharge at $site must have the same length"))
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

Query true discharge at a site for a vector or range of finite times in hours
from the same origin as the observations. A scalar requests one time.
"""
struct Target{S<:Site} <: RiverPoint
    site::S
    time::Vector{Float64}

    Target(site::Site, time) = new{typeof(site)}(site, finite_series(time, "target time"))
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

"""
    site_times(inputs)

Expand a vector of observations, targets, or predictions into single-time
targets for a covariance matrix, preserving site and time order.
For example, `kernelmatrix(model.kernel, site_times(readings))` gives one
row and column per gauge reading.
"""
function site_times(inputs::AbstractVector{<:RiverPoint})
    return [Target(x.site, t) for x in inputs for t in x.time]
end
