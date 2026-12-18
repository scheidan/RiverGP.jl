# RiverGP.jl

RiverGP uses Gaussian process regression to estimate discharge at ungauged sites and forecast when a flow peak will arrive downstream. The model combines gauge readings with a description of how water moves through the river network.

## Installation

RiverGP requires Julia 1.10 or later. Activate the project where you want to use RiverGP, then run these commands in Julia. Replace `/absolute/path/to/RiverGP` with the path to your local checkout. The example uses KernelFunctions.jl to describe how inflows vary over time.

```julia
import Pkg
Pkg.develop(path="/absolute/path/to/RiverGP")
Pkg.add("KernelFunctions")
```

## Minimal example

Two tributaries, `r12` and `r13`, flow into reach `r11`. At hour 5, gauge B on `r11` records a discharge of 18.2 m³/s. Use the four most recent readings to forecast discharge 2 km downstream at 15-minute intervals through hour 8.

```text
r12 (5 km) ──┐
             ├── r11 ──────────────► Gauge B ──────► Outlet
r13 (6 km) ──┘   0 km                6 km            8 km
```

```julia
using RiverGP, KernelFunctions

r11 = Reach(:r11; to=nothing, length_km=8, routing=GammaRouting(speed_kmh=4, scale_h=0.5625))
r12 = Reach(:r12; to=:r11, length_km=5, routing=FixedSpeed(speed_kmh=5))
r13 = Reach(:r13; to=:r11, length_km=6, routing=AdvectionDiffusion(speed_kmh=4, diffusivity_km2_h=2))

sources = [
    PointSource(Site(r12, 0), 5.0, 2.5^2 * with_lengthscale(ExponentialKernel(), 2.0)),
    PointSource(Site(r13, 0), 3.0, 1.5^2 * with_lengthscale(Matern32Kernel(), 4.0)),
]
model = RiverModel([r11, r12, r13], sources)

gauge = Site(r11, 6; name="B")
readings = [Observation(gauge, 2:5, [8.0, 8.1, 8.0, 18.2], 0.6)]
targets = [Target(Site(r11, 8), 5:0.25:8)]

fitted = condition(model, readings)
ll = logpdf(model, readings)  # ≈ -36.1361
predictions = predict(fitted, targets)
peak = argmax(p -> p.mean, predictions)
(peak.time, peak.mean, peak.sd)
```

The predicted mean discharge peaks at **17.91 m³/s at hour 6.5**, an hour and a half after the last reading. The posterior standard deviation at that time is 1.13 m³/s.

## Usage

### Define the network

A `Reach` is a river segment with a unique ID, a finite positive length in kilometres, and a routing model. Set `to` to the ID of the next reach downstream. Several tributaries can flow into the same reach. Every downstream ID must refer to a reach in the model, and every path must end at an outlet (`to=nothing`).

Use `Site(reach, km)` to locate a point source, gauge, or prediction site. Measure distance along the channel from the upstream end of the reach. Both endpoints are valid, and the distance starts again at zero on each new reach. In the example, `Site(r11, 0)` is the confluence and `Site(r11, 8)` is the outlet.

You can give a site a display name, as in `gauge = Site(r11, 6; name="B")`. Access its name with `gauge.name`, its reach ID with `gauge.reach`, and its distance with `gauge.km`.

### Choose a routing model

Choose one routing model per reach. All parameters must be finite and positive. In all three models, the mean travel time in hours is the distance travelled in kilometres divided by the wave speed in km/h.

| Routing model | How a discharge pulse travels |
|---|---|
| `FixedSpeed(speed_kmh=2.0)` | The pulse arrives after a fixed delay and retains its shape. |
| `GammaRouting(speed_kmh=4.0, scale_h=0.5)` | Travel times follow a gamma distribution. Increasing the scale parameter (hours) broadens the pulse without changing the mean travel time. |
| `AdvectionDiffusion(speed_kmh=4.0, diffusivity_km2_h=2.0)` | The pulse spreads through longitudinal diffusion. Increasing the diffusivity (km²/h) broadens the pulse without changing the mean travel time. |

### Specify the inflows

You can mix two types of inflow in one model. Each source is independent of the others, even when they use the same kernel. At a confluence, the incoming flows add together.

- `PointSource(site, mean, kernel)` adds water at a single location. Its mean and standard deviation are in m³/s. This constructor replaces `Source` and takes the same arguments.
- `DiffusiveSource(reach, mean, kernel)` adds water uniformly along a reach. Its mean and standard deviation are in m³/s/km. At any given time, every kilometre receives the same inflow. Water entering farther upstream takes longer on average to reach a gauge.

For either type, supply the mean as a constant or a function of time in hours. Routing evaluates the function at `t - delay`, which can precede the first gauge reading. Supply a KernelFunctions.jl temporal covariance kernel. For a standard deviation of σ, multiply a unit-variance kernel by σ².

In the minimal example, the tributaries supply 5 and 3 m³/s on average. To add a uniform inflow along the 8 km of `r11`, extend the example with this code.

```julia
rate_kernel = 0.2^2 * with_lengthscale(ExponentialKernel(), 2.0)
lateral = DiffusiveSource(r11, 0.5, rate_kernel)
mixed = RiverModel([r11, r12, r13], [sources..., lateral])
predictions = predict(condition(mixed, readings), targets)
```

Only the first 6 km contribute to gauge B. The new source adds 6 × 0.5 = 3 m³/s there, bringing the prior mean to 11 m³/s. At the outlet, the full reach contributes 4 m³/s, bringing the prior mean to 12 m³/s.

RiverGP divides the contributing length into `n_delay` equal sections and routes each section's inflow from its midpoint. The covariance accounts for the shared temporal process across all sections.

### Add gauge readings and predict discharge

Build a `RiverModel` from a vector of reaches and a vector of sources. Use `model[id]` to look up a reach. Display `model` in the Julia REPL to see the reaches, their lengths, and their downstream connections.

Measure all times in hours from a common starting point. Each gauge and prediction site can use its own sampling times. For a single reading or prediction, use a one-element vector such as `[5.0]`.

1. Create an `Observation(site, time, discharge, error_sd)` for each gauge series. Supply finite times and discharges in vectors of equal length. Express both discharge and the standard deviation of the measurement error (`error_sd`) in m³/s. The model assumes independent errors across readings. Each instrument can have its own `error_sd`, even if two instruments share a site.
2. Call `fitted = condition(model, readings)` with a vector of observations containing at least one reading. For a forecast, include only readings available when you issue it. To reconstruct past discharge, you can use the full record. Conditioning leaves the routing and covariance parameters unchanged.
3. Create a `Target(site, time)` for each prediction site with a vector or range of finite times. Pass the vector of targets to `predict(fitted, targets)`. You can reuse `fitted` for new sites and times.

### Interpret the predictions

`predict` returns one `Prediction` per requested time. It preserves the order of the targets and the order of times within each target. Each prediction `p` records the site, its optional name, and the time. The fields `p.mean` and `p.sd` give the posterior mean and standard deviation of **true discharge** in m³/s.

- An approximate pointwise 95% interval for true discharge is `p.mean ± 1.96 * p.sd`. At low flows, the lower bound can be negative.
- For a future gauge reading with independent measurement error, use `sqrt(p.sd^2 + error_sd^2)` as the standard deviation.

To correct a forecast from another model, subtract the modelled discharge from the observed discharge at each gauge. Condition a RiverGP model with zero-mean sources on these residuals, then add the predicted residual to the original forecast.

## Reference

The constructors in the table also accept keyword arguments.

| Call | Result |
|---|---|
| `Reach(id; to, length_km, routing)` | A river segment with a downstream connection, length, and routing model. |
| `Site(reach, km; name=nothing)` | A location on a reach with an optional display name. |
| `PointSource(site, mean, kernel)` | An inflow at one site, with mean in m³/s and covariance in (m³/s)². Use `PointSource(site, kernel)` for a mean of zero. |
| `DiffusiveSource(reach, mean, kernel)` | A uniform inflow along a reach, with mean in m³/s/km and covariance in (m³/s/km)². Use `DiffusiveSource(reach, kernel)` for a mean of zero. |
| `Observation(site, time, discharge, error_sd)` | A series of gauge readings with a common standard deviation for measurement error. |
| `Target(site, time)` | A request for discharge estimates at one site and one or more times. |
| `Prediction(site, time, mean, sd)` | The posterior mean and standard deviation of true discharge at one site and time. |
| `RiverModel(reaches, sources; n_delay=32)` | A prior model for discharge. The positive integer `n_delay` sets the number of delays per travel-time distribution and the number of sections per uniform inflow. Increase it to check how sensitive predictions are to the approximation. |
| `RiverGP.logpdf(model, readings)` | The joint log marginal likelihood of the gauge readings under the model. |
| `RiverGP.condition(model, readings)` | A model conditioned on the gauge readings. |
| `RiverGP.predict(fitted, targets)` | A vector of predictions with fields `site`, `time`, `mean`, and `sd`. |
| `RiverKernel(model)` | The prior covariance kernel for true discharge. After conditioning, `fitted.kernel` gives you the prior kernel used for the fit. |

You can use `k = RiverKernel(model)` with KernelFunctions.jl or AbstractGPs.jl. Call `k(a, b)` with two targets that each specify a single time. For a covariance matrix, call `kernelmatrix(k, points)` with a vector of such targets.

For background on flow connectivity and wave travel in river networks, see [Ver Hoef et al. (2006)](https://doi.org/10.1007/s10651-006-0022-8) and [Paiva et al. (2015)](https://doi.org/10.1002/2014WR015618).
