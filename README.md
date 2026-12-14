# RiverGP.jl

RiverGP uses gauge readings to estimate discharge at ungauged locations and forecast the arrival of a flow peak downstream on a river network.

## Installation

RiverGP requires Julia 1.10 or later.

Install it with:
`Pkg.develop(path="/absolute/path/to/RiverGP")`, substituting the path to your checkout. Run `Pkg.add("KernelFunctions")` in that project to define the source kernels used below.

## Usage

### River coordinates

A `Reach` is a channel segment oriented downstream. Its upstream end is at `km=0` and its downstream end is at `km=length_km`. Measure distance along the channel. The coordinate starts again at zero on the next reach.

Connect the reaches with `network = RiverNetwork(reaches)`. Each reach's `to` names the next downstream reach. Use `to=nothing` at an outlet. Several tributaries can feed the same reach. Construct a location with `Site(reach, km)`. You can add a display label with `Site(reach, km; name="Mill Bridge")` and retrieve it as `site.name`. Both endpoints are valid. For example, on a 5 km reach, a site at 5 km is valid and a site at 5.1 km raises an error. Display `network` in the Julia REPL to see its reaches, lengths, and downstream connections.

[[add illustration here]]

### What to supply

Supply a network, a vector of `Source` objects, a vector of `Observation` objects, and a vector of `Target` objects. Discharge, mean flow, and measurement-error standard deviations are all in **m³/s**.

| Input | What to supply | Meaning |
|---|---|---|
| Network | `RiverNetwork(reaches)` | Give each `Reach` a unique ID, a finite positive length in km, and a routing model. Every downstream ID must exist and each path must end at an outlet. |
| `sources` | `Source(site, kernel)` | One location where flow fluctuations enter the river, such as a headwater or lateral inflow. Its KernelFunctions.jl kernel describes temporal covariance at that source. |
| `readings` | `Observation(site, time, discharge, error_sd)` | One observed discharge and its finite, nonnegative measurement-error standard deviation. Errors are independent across readings. Supply at least one reading to condition the model. |
| `targets` | `Target(site, time)` | One location and time where you want to estimate true discharge, including at ungauged sites. |

Use the same `Site` for all readings from a gauge. Each instrument can supply its own `error_sd`, even when two instruments share coordinates. Measure `time` in hours from a common origin.

**Source variability.** Give each independent source its own kernel. For a source with standard deviation σ and a unit-variance temporal correlation kernel, multiply the kernel by σ². For example, `2.0^2 * with_lengthscale(ExponentialKernel(), 3.0)` specifies a standard deviation of 2 m³/s and correlation that decays to 1/e after 3 hours. Fluctuations from different sources add where their water meets. Sites that share a source can therefore inform one another.

**Reach routing.** Choose one of three models for each reach. All parameters must be finite and positive. At speed `speed_kmh`, the mean travel time in hours is the traversed distance in kilometres divided by that speed.

| Routing model | When to use it |
|---|---|
| `FixedSpeed(speed_kmh=2.0)` | A peak travels downstream with a delay and retains its shape. |
| `GammaRouting(speed_kmh=4.0, scale_h=0.5)` | A peak broadens during travel. A larger gamma scale (hours) gives a wider spread of arrival times at the same speed. |
| `AdvectionDiffusion(speed_kmh=4.0, diffusivity_km2_h=2.0)` | A wave travels at a given speed and spreads by longitudinal diffusion. A larger diffusivity (km²/h) broadens its arrival-time distribution. |

**Mean discharge.** Supply `mean_flow` separately from the source kernels. Use a number for a constant baseline, or a function `mean_flow(site, time)` that returns the expected discharge at every gauge and target. The function always receives a `Site`. You can key a dictionary of means by site because equality uses only its reach and kilometre. To correct a hydrological forecast, use modeled discharge as this function and observed discharge as the readings. The prediction then includes the modeled baseline plus the estimated flow residual.

### What you can predict

Build a `RiverModel` with the reaches, sources, and mean flow. Conditioning uses the supplied routing and covariance parameters to update discharge estimates from the gauge readings. You can then query the fitted model at any valid river position and time. For reconstruction you can use the full record. For a forecast issued at a particular hour, condition only on readings available by that hour. You can request further targets from the same fitted model.

The result is a vector of `Prediction` objects in target order. Each contains the target’s `site` (including its name), `time`, and the posterior `mean` and `sd` of **true discharge**. A pointwise 95% Gaussian interval is approximately `mean ± 1.96 * sd` and can extend below zero at low flow. For the uncertainty of a future independent gauge reading, add its measurement-error variance to the predicted variance before taking the square root.

## Minimal Example

A gauge records 14 m³/s one kilometre before the end of the upper reach. Estimate discharge one kilometre into the lower reach, one hour later.

```julia
using RiverGP, KernelFunctions

# Connect two reaches. The wave travels 2 km in one hour on either reach.
routing = FixedSpeed(speed_kmh=2.0)
upper = Reach(id=:upper, to=:lower,  length_km=5.0, routing=routing)
lower = Reach(id=:lower, to=nothing, length_km=3.0, routing=routing)
network = RiverNetwork(reaches=[upper, lower])

# Fluctuations enter at the headwater, with SD 2 m³/s and a 3-hour time scale.
kernel = 2.0^2 * with_lengthscale(ExponentialKernel(), 3.0)
sources = [Source(site=Site(reach=upper, km=0), kernel=kernel)]
model = RiverModel(network=network, sources=sources, mean_flow=10.0)

# At hour zero, observe discharge at gauge A with a measurement SD of 0.5 m³/s.
station = Site(reach=upper, km=4, name="Gauge A")
readings = [Observation(site=station, time=0.0, discharge=14.0, error_sd=0.5)]
fitted = RiverGP.condition(model, readings)

# Predict true discharge when the wave reaches the ungauged location.
targets = [Target(site=Site(reach=lower, km=1), time=1.0)]
prediction = only(RiverGP.predict(fitted, targets))
(prediction.mean, prediction.sd)
```

The predicted mean is **13.76 m³/s** and the standard deviation is **0.49 m³/s**. At the chosen travel lag both sites see the same source fluctuation. Uncertainty in the gauge reading draws the estimate slightly toward the 10 m³/s baseline.

## Reference

The constructors below also accept keyword arguments, as in the minimal example. Use `network=...` for the network argument to `RiverModel` and `RiverKernel`.

| Call | Result |
|---|---|
| `Reach(id; to, length_km, routing)` | A directed reach with the specified downstream neighbor, length, and travel-time model. |
| `RiverNetwork(reaches)` | A validated network. Use `network[id]` to retrieve a reach. |
| `Site(reach, km; name=nothing)` | A validated river coordinate with an optional display name for a source, gauge, reading, or prediction target. |
| `Source(site, kernel)` | An independent flow contribution at a site with its own temporal covariance kernel. |
| `Observation(site, time, discharge, error_sd)` | A reading with a finite time and discharge and a finite, nonnegative measurement-error standard deviation. |
| `Target(site, time)` | A query for true discharge at a site and time. |
| `Prediction(site, time, mean, sd)` | An estimate of true discharge and its standard deviation, both in m³/s. |
| `RiverModel(network, sources; mean_flow, n_delays=32)` | A river model with the supplied baseline and source covariances. For distributed travel times, increase the positive integer `n_delays` to check the numerical sensitivity of predictions. |
| `RiverGP.condition(model, readings)` | A fitted model conditioned on the supplied observations and their measurement errors. |
| `RiverGP.predict(fitted, targets)` | One `Prediction` per target with fields `site`, `time`, `mean`, and `sd`. Access coordinates as `p.site.reach` and `p.site.km`. |
| `RiverKernel(network, sources; n_delays=32)` | A discharge covariance kernel for direct use with KernelFunctions.jl or AbstractGPs.jl. Call `k(a, b)` on two `Target`, `Observation`, or `Prediction` objects. |

For background on flow connectivity and wave travel in river-network models, see [Ver Hoef et al. (2006)](https://doi.org/10.1007/s10651-006-0022-8) and [Paiva et al. (2015)](https://doi.org/10.1002/2014WR015618).
