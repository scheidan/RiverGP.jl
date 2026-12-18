# RiverGP.jl

RiverGP uses Gaussian process regression to estimate discharge at ungauged sites and forecast how flow peaks travel downstream. You specify where water enters the network and how long it takes to travel along each reach. RiverGP combines this information with gauge readings to predict discharge and quantify uncertainty.

[Installation](#installation) · [Minimal example](#minimal-example) · [Usage](#usage) · [API](#api) · [Reference](#reference)

## Installation

RiverGP requires Julia 1.10 or later

```julia
import Pkg
Pkg.add(url="https://github.com/scheidan/RiverGP.jl.git")
```

## Minimal example

Two tributaries, `r12` and `r13`, flow into reach `r11`. At hour 5, gauge B records a discharge of 18.2 m³/s. When will the flow peak reach the outlet, 2 km downstream?

```text
r12 (5 km) ──┐
             ├── r11 ──────────────► Gauge B ──────► Outlet
r13 (6 km) ──┘   0 km                6 km            8 km
```

Use the four most recent readings to predict discharge at the outlet every 15 minutes through hour 8.

```julia
using RiverGP, KernelFunctions

# Each reach has its own travel-time model.
r11 = Reach(:r11; to=nothing, length_km=8, routing=GammaRouting(speed_kmh=4, scale_h=0.5625))
r12 = Reach(:r12; to=:r11, length_km=5, routing=FixedSpeed(speed_kmh=5))
r13 = Reach(:r13; to=:r11, length_km=6, routing=AdvectionDiffusion(speed_kmh=4, diffusivity_km2_h=2))

# The tributaries supply 5 and 3 m³/s on average.
sources = [
    PointSource(Site(r12, 0), 5.0, 2.5^2 * with_lengthscale(ExponentialKernel(), 2.0)),
    PointSource(Site(r13, 0), 3.0, 1.5^2 * with_lengthscale(Matern32Kernel(), 4.0)),
]
model = RiverModel([r11, r12, r13], sources)

# Gauge B has a measurement error standard deviation of 0.6 m³/s.
gauge = Site(r11, 6; name="B")
readings = [Observation(gauge, 2:5, [8.0, 8.1, 8.0, 18.2], 0.6)]
outlet = Site(r11, 8)
targets = [Target(outlet, 5:0.25:8)]

fitted = condition(model, readings)
predictions = predict(fitted, targets)
peak = argmax(p -> p.mean, predictions)
(peak.time, peak.mean, peak.sd)
```

The predicted mean discharge at the outlet peaks at **17.91 m³/s at hour 6.5**, an hour and a half after the last reading. The posterior standard deviation at that time is 1.13 m³/s.

## Usage

### Define the network

A reach is a river segment with a unique ID, a finite positive length in kilometres, and a routing model. Set `to` to the ID of the next reach downstream. Several tributaries can flow into the same reach. Every downstream ID must refer to a reach in the model, and every path must end at an outlet (`to=nothing`).

Measure distance along the channel from the upstream end of each reach. Both endpoints are valid. In the [minimal example](#minimal-example), `Site(r11, 0)` is the confluence and `Site(r11, 8)` is the outlet.

### Choose a routing model

All three models give the same mean travel time for a given distance and wave speed. For example, a wave travelling at 4 km/h takes 2 hours on average to cover 8 km. The models differ in how much a pulse spreads as it travels.

- `FixedSpeed` shifts the pulse in time and preserves its shape.
- `GammaRouting` uses a gamma distribution of travel times. Increasing `scale_h` broadens the pulse.
- `AdvectionDiffusion` models spreading by longitudinal diffusion. Increasing `diffusivity_km2_h` broadens the pulse.

### Specify the inflows

Use a `PointSource` for water entering at a single site and a `DiffusiveSource` for water entering uniformly along a reach. You can mix both types in one model. Sources are independent, even if they use the same kernel. Their flows add at confluences. A gauge reading can therefore inform predictions at other sites that share a source with the gauge.

For either source, supply the mean as a constant or a function of time in hours. Routing evaluates this function at `t - delay`, which can precede the first gauge reading. To specify a standard deviation of σ, multiply a unit-variance temporal kernel by σ².

#### Add a uniform lateral inflow

Extend the minimal example by adding a mean inflow of 0.5 m³/s per kilometre along `r11`, with a standard deviation of 0.2 m³/s per kilometre.

```julia
rate_kernel = 0.2^2 * with_lengthscale(ExponentialKernel(), 2.0)
lateral = DiffusiveSource(r11, 0.5, rate_kernel)
mixed = RiverModel([r11, r12, r13], [sources..., lateral])
mixed_predictions = predict(condition(mixed, readings), targets)
```

At any given time, every kilometre receives the same inflow. Water entering farther upstream takes longer on average to reach a gauge. Only the first 6 km contribute to gauge B, while all 8 km contribute to the outlet.

| Site | Mean lateral inflow upstream of the site | Prior mean discharge |
|---|---:|---:|
| Confluence | 0 m³/s | 8 m³/s |
| Gauge B | 3 m³/s | 11 m³/s |
| Outlet | 4 m³/s | 12 m³/s |

RiverGP divides the contributing length into `n_delay` equal sections and routes each section's inflow from its midpoint. The covariance accounts for the shared temporal process across all sections.

### Condition on readings and predict discharge

Measure all times in hours from a common starting point. Each gauge and prediction site can have its own sampling times. Use a one-element vector such as `[5.0]` for a single time.

1. Create one `Observation` per gauge series. Supply finite times and discharges in vectors of equal length. Measurement errors are independent across readings. Each instrument can have its own error standard deviation, even at the same site.
2. Call `fitted = condition(model, readings)` with at least one reading. For a forecast, include only readings available when you issue it. To reconstruct past discharge, you can use the full record. Conditioning leaves routing and covariance parameters unchanged.
3. Create one `Target` per prediction site and call `predict(fitted, targets)`. You can reuse `fitted` for new sites and times.

### Interpret the predictions

RiverGP returns one prediction per requested time, preserving the order of the targets and the times within each target. For each prediction `p`, the fields `p.mean` and `p.sd` describe **true discharge** in m³/s.

- An approximate pointwise 95% interval for true discharge is `p.mean ± 1.96 * p.sd`. At low flows, the lower bound can be negative.
- For a future gauge reading with independent measurement error, use `sqrt(p.sd^2 + error_sd^2)` as the standard deviation.

To correct a forecast from another model, subtract the modelled discharge from the observed discharge at each gauge. Condition a RiverGP model with zero-mean sources on these residuals, then add the predicted residual to the original forecast.

## API

You can also pass constructor arguments by name. For example, `Site(reach=r11, km=6, name="B")` and `Site(r11, 6; name="B")` create the same site.

### Network and routing

| Constructor | Description |
|---|---|
| `Reach(id; to, length_km, routing)` | A river segment draining into reach `to`. Use `to=nothing` at an outlet. |
| `Site(reach, km; name=nothing)` | A location measured in kilometres from the upstream end. The fields `site.reach`, `site.km`, and `site.name` store the reach ID, distance, and optional display name. |
| `FixedSpeed(; speed_kmh)` | A fixed travel time equal to distance divided by wave speed. |
| `GammaRouting(; speed_kmh, scale_h)` | Gamma-distributed travel times with scale `scale_h` in hours. |
| `AdvectionDiffusion(; speed_kmh, diffusivity_km2_h)` | Inverse Gaussian travel times with longitudinal diffusivity in km²/h. |

All routing parameters must be finite and positive. Wave speeds are in km/h.

### Sources and model

| Constructor | Description |
|---|---|
| `PointSource(site, mean, kernel)` | Inflow at one site, with mean in m³/s and temporal covariance in (m³/s)². |
| `DiffusiveSource(reach, mean, kernel)` | Uniform inflow along a reach, with mean in m³/s/km and temporal covariance in (m³/s/km)². |
| `RiverModel(reaches, sources; n_delay=32)` | A discharge prior built from a vector of reaches and a vector of sources. Use `model[id]` to look up a reach. |

For a zero mean, use `PointSource(site, kernel)` or `DiffusiveSource(reach, kernel)`. In older code, replace `Source` with `PointSource` and keep the same arguments.

The positive integer `n_delay` sets the number of delays used to approximate each travel-time distribution and the number of sections used for each uniform inflow. Increase it to check how sensitive predictions are to these approximations.

### Observations and inference

| Call | Description |
|---|---|
| `Observation(site, time, discharge, error_sd)` | A gauge series with one measurement error standard deviation for all readings. Both `discharge` and `error_sd` are in m³/s. |
| `Target(site, time)` | A prediction request at one site for a vector or range of times in hours. |
| `condition(model, readings)` | Return a discharge model conditioned on a vector of observations. |
| `predict(fitted, targets)` | Return a vector of `Prediction` objects for the requested sites and times. |
| `Prediction(site, time, mean, sd)` | The posterior mean and standard deviation of true discharge at one site and time. |
| `logpdf(model, readings)` | Return the joint log marginal likelihood of the gauge readings, including measurement error. |

For example, compare the two inflow models using the same gauge readings.

```julia
ll = logpdf(model, readings)        # ≈ -36.14
ll_mixed = logpdf(mixed, readings)  # ≈ -29.77
```

The model with a uniform lateral inflow assigns a higher probability density to these four readings. To compare forecast accuracy, evaluate predictions against readings withheld from both models.

### Prior covariance

`RiverKernel(model)` returns the prior covariance kernel for true discharge. It works with KernelFunctions.jl and AbstractGPs.jl. You can also construct it directly with `RiverKernel(reaches, sources; n_delay=32)`. After conditioning, `fitted.kernel` still refers to the prior kernel.

Use one time per target when evaluating the kernel. The following example calculates the covariance between gauge B at hour 5 and the outlet at hour 6.5, then builds the covariance matrix for both sites and times.

```julia
k = RiverKernel(model)
a = Target(gauge, [5.0])
b = Target(outlet, [6.5])
covariance = k(a, b)
K = kernelmatrix(k, [a, b])
```

The entries of `K` are in (m³/s)² and exclude measurement error.

## Reference

- Ver Hoef, J. M., Peterson, E., & Theobald, D. (2006). [Spatial statistical models that use flow and stream distance](https://doi.org/10.1007/s10651-006-0022-8). *Environmental and Ecological Statistics*, 13, 449–464.
- Skøien, J. O., & Blöschl, G. (2007). [Spatiotemporal topological kriging of runoff time series](https://doi.org/10.1029/2006WR005760). *Water Resources Research*, 43, W09419.
- Paiva, R. C. D., Durand, M. T., & Hossain, F. (2015). [Spatiotemporal interpolation of discharge across a river network by using synthetic SWOT satellite data](https://doi.org/10.1002/2014WR015618). *Water Resources Research*, 51, 430–449.
