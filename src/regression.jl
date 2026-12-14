"""
    RiverModel(reaches, sources; mean_flow, n_delays=32)
    RiverModel(; network, sources, mean_flow, n_delays=32)

Define a prior for river discharge. Supply the network and source inputs
described in [`RiverKernel`](@ref). `n_delays` controls the resolution of
distributed travel times and must be a positive integer.

`mean_flow` is required. Pass a constant discharge in m³/s, or a function
`mean_flow(site, time)` that returns a finite discharge at each gauge and
target. The function receives a [`Site`](@ref). To correct a hydrological
forecast, return modeled discharge from this function and pass observed
discharge to [`condition`](@ref).

# Example

```julia
using RiverGP, KernelFunctions

main_reach = Reach(:main; to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))
network = RiverNetwork([main_reach])
sources = [Source(Site(main_reach, 0), 4.0 * ExponentialKernel())]
model = RiverModel(network, sources; mean_flow=10.0)
```
"""
struct RiverModel{K<:RiverKernel,M}
    kernel::K
    mean_flow::M
end

function RiverModel(reaches, sources; mean_flow, n_delays=32)
    return RiverModel(RiverKernel(reaches, sources; n_delays), mean_flow)
end

RiverModel(; network, sources, mean_flow, n_delays=32) = RiverModel(network, sources; mean_flow, n_delays)

function prior_mean(model, x)
    f = model.mean_flow
    value = f isa Real ? f : f(x.site, x.time)
    return finite_value(value, "mean discharge at $x")
end

"""
    RiverPosterior

A discharge model conditioned on gauge readings. Obtain it with
[`condition`](@ref) and pass it to [`predict`](@ref) to query new targets.
"""
struct RiverPosterior{M,P}
    model::M
    gp::P
end

function prediction_sd(kernel, x, variance)
    # At a noiseless observation, subtracting the explained variance from the
    # prior variance can round slightly below zero. Scale the tolerance to that
    # site's variance so a genuinely inconsistent covariance still raises an error.
    if variance < 0 && -variance <= sqrt(eps(Float64)) * kernel(x, x)
        return 0.0
    end
    return sqrt(variance)
end

"""
    condition(model::RiverModel, observations::AbstractVector{<:Observation})

Fit the model to a nonempty vector of [`Observation`](@ref) objects. Each
observation supplies its site, time, discharge and measurement-error standard
deviation. Errors are independent per observation, so instruments at the same
site may supply different uncertainties.

Return a [`RiverPosterior`](@ref) for [`predict`](@ref). For a forecast, include
only observations available by the forecast issue time.
"""
function condition(model::RiverModel, observations::AbstractVector{<:Observation})
    isempty(observations) && throw(ArgumentError("at least one observation is required"))
    points = [Target(position(model.kernel.reaches, obs.site), obs.time) for obs in observations]

    # AbstractGPs takes variances and keeps the factorization for reuse.
    prior = AbstractGPs.GP(x -> prior_mean(model, x), model.kernel)
    fx = prior(points, [o.error_sd^2 for o in observations])
    return RiverPosterior(model, AbstractGPs.posterior(fx, [o.discharge for o in observations]))
end

"""
    predict(posterior::RiverPosterior, targets)

Predict true discharge at a vector of [`Target`](@ref) objects. Use the same
time origin as the readings. You can also query the sites and times of existing
[`Observation`](@ref) or [`Prediction`](@ref) objects.

Return a vector of [`Prediction`](@ref) objects in target order. Each contains
the target’s `site` and `time` and the posterior `mean` and `sd` in m³/s.
For the variance of a future independent gauge reading, add its measurement-error
variance to `sd^2`. The same posterior can be queried repeatedly.
"""
function predict(posterior::RiverPosterior, targets::AbstractVector{<:RiverPoint})
    isempty(targets) && return Prediction[]
    kernel = posterior.model.kernel
    xs = [Target(position(kernel.reaches, x.site), x.time) for x in targets]
    μ, v = AbstractGPs.mean_and_var(posterior.gp(xs, 0.0))
    return [Prediction(x.site, x.time, m, prediction_sd(kernel, x, variance))
            for (x, m, variance) in zip(xs, μ, v)]
end
