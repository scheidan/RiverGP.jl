function positive_parameter(name, value)
    value isa Real || throw(ArgumentError("$name must be a finite positive number"))
    x = Float64(value)
    isfinite(x) && x > 0 || throw(ArgumentError("$name must be finite and positive"))
    return x
end

"""
    FixedSpeed(; speed_kmh)

Route a discharge pulse downstream without changing its shape. The wave speed
`speed_kmh` (km/h) must be finite and positive. Over a distance of `d`
kilometres, the delay is exactly `d / speed_kmh` hours.

For example, `FixedSpeed(speed_kmh=4.0)` shifts a pulse by two hours over 8 km.
"""
struct FixedSpeed
    speed_kmh::Float64
    FixedSpeed(; speed_kmh) = new(positive_parameter(:speed_kmh, speed_kmh))
end

"""
    GammaRouting(; speed_kmh, scale_h)

Route a discharge pulse downstream using a gamma distribution for travel
times. The wave speed `speed_kmh` (km/h) and the scale parameter `scale_h`
(hours) must both be finite and positive.

Over a distance of `d` kilometres, the mean travel time is `d / speed_kmh`
hours and the variance is `(d / speed_kmh) * scale_h` in h². Increasing
`scale_h` spreads the pulse over a wider range of arrival times without
changing the mean travel time.
"""
struct GammaRouting
    speed_kmh::Float64
    scale_h::Float64
    GammaRouting(; speed_kmh, scale_h) =
        new(positive_parameter(:speed_kmh, speed_kmh), positive_parameter(:scale_h, scale_h))
end

"""
    AdvectionDiffusion(; speed_kmh, diffusivity_km2_h)

Route a discharge pulse downstream at a constant wave speed while allowing
it to spread through longitudinal diffusion. The wave speed `speed_kmh`
(km/h) and diffusivity `diffusivity_km2_h` (km²/h) must both be finite
and positive.

The travel time over `d` kilometres follows an inverse Gaussian distribution
with mean `d / speed_kmh` hours and variance
`2 * diffusivity_km2_h * d / speed_kmh^3` in h². Increasing the diffusivity
spreads the pulse over a wider range of arrival times.
"""
struct AdvectionDiffusion
    speed_kmh::Float64
    diffusivity_km2_h::Float64
    AdvectionDiffusion(; speed_kmh, diffusivity_km2_h) =
        new(positive_parameter(:speed_kmh, speed_kmh), positive_parameter(:diffusivity_km2_h, diffusivity_km2_h))
end

const ReachRouting = Union{FixedSpeed,GammaRouting,AdvectionDiffusion}

# source_delays passes positive distances and skips zero-length segments.
travel_time(m::FixedSpeed, d) = d / m.speed_kmh
travel_time(m::GammaRouting, d) = Gamma(d / (m.speed_kmh * m.scale_h), m.scale_h)
travel_time(m::AdvectionDiffusion, d) = InverseGaussian(d / m.speed_kmh, d^2 / (2 * m.diffusivity_km2_h))

# Approximate a reach's response with equally weighted delays (hours). A number
# shifts the entire hydrograph by exactly that many hours.
function route_delays(incoming, delay::Real, n)
    isfinite(delay) && delay >= 0 || throw(ArgumentError("travel time must be finite and nonnegative"))
    return incoming .+ delay
end

# Reduce n² equally weighted arrivals to n by averaging equal-probability groups.
function compress_delays!(arrivals, n)
    sort!(arrivals)
    return [sum(@view arrivals[i:(i + n - 1)]) / n for i in 1:n:length(arrivals)]
end

function combine_delays(incoming, delays, n)
    length(incoming) == 1 && return only(incoming) .+ delays
    length(delays) == 1 && return incoming .+ only(delays)
    return compress_delays!(vec(incoming .+ transpose(delays)), n)
end

function route_delays(incoming, law::Union{Gamma,InverseGaussian}, n)
    delays = [quantile(law, (i - 0.5) / n) for i in 1:n]
    return combine_delays(incoming, delays, n)
end

# Integrate over entry locations using the midpoint of each equal-length
# interval. The contributing length scales this normalised response separately.
function uniform_delays(routing::FixedSpeed, distance, n)
    return [travel_time(routing, distance * ((i - 0.5) / n)) for i in 1:n]
end

function uniform_delays(routing::Union{GammaRouting,AdvectionDiffusion}, distance, n)
    laws = [travel_time(routing, distance * ((i - 0.5) / n)) for i in 1:n]
    arrivals = [quantile(law, (j - 0.5) / n) for law in laws for j in 1:n]
    return compress_delays!(arrivals, n)
end

"""
    source_delays(source, site, reaches, n)

Return the equally weighted travel times in hours from the source to the
site. Use a single delay for a fixed travel time and `n` delays for a
distribution of travel times. Return an empty vector if water from the
source cannot reach the site.
"""
function source_delays(source, site, reaches, n)
    name, km = source.reach, source.km
    delays = [0.0]
    for _ in 1:length(reaches)
        reach = reaches[name]
        if name == site.reach && site.km < km
            return Float64[]
        end
        distance = (name == site.reach ? site.km : reach.length_km) - km
        if distance > 0
            delays = route_delays(delays, travel_time(reach.routing, distance), n)
        end
        name == site.reach && return delays
        isnothing(reach.to) && return Float64[]
        name, km = reach.to, 0.0
    end
    throw(ArgumentError("downstream path contains a cycle"))
end
