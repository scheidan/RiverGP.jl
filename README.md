# RiverGP.jl

RiverGP uses Gaussian process regression to estimate discharge at
ungauged sites and forecast how flow peaks travel downstream,
depending on the network and how speeds.

[Installation](#installation) · [Minimal example](#minimal-example) · [Usage](#usage) · [API](#api) · [Reference](#reference)



https://github.com/user-attachments/assets/a62203c3-d6c1-43ee-bce8-e987d936e5cc



## Installation

RiverGP requires Julia 1.10 or later

```julia
import Pkg
Pkg.add(url="https://github.com/scheidan/RiverGP.jl.git")
```

## Minimal example

Two tributaries, `r12` and `r13`, flow into reach `r11`.

```text
r12 (5 km) ──┐
             ├── r11 ────────────── | ──────► Outlet
r13 (6 km) ──┘   0 km        Gauge B (6 km)     8 km
```

We use the four most recent readings to predict discharge at the
outlet every 15 minutes from 05:00 through 08:00.

```julia
using Dates, RiverGP, KernelFunctions

# Each reach has its own travel-time model.
r11 = Reach(:r11; to=nothing, length_km=8, routing=GammaRouting(speed_kmh=4, scale_h=0.5625))
r12 = Reach(:r12; to=:r11, length_km=5, routing=FixedSpeed(speed_kmh=5))
r13 = Reach(:r13; to=:r11, length_km=6, routing=AdvectionDiffusion(speed_kmh=4, diffusivity_km2_h=2))

# The tributaries supply 5 and 3 m³/s on average.
sources = [
    PointSource(Site(r12, 0), 5.0, 2.5^2 * with_lengthscale(ExponentialKernel(), 2.0)),
    PointSource(Site(r13, 0), 3.0, 1.5^2 * with_lengthscale(Matern32Kernel(), 4.0)),
    DiffusiveSource(r11, 0.5, 0.2^2 * with_lengthscale(ExponentialKernel(), 2.0)),
]
model = RiverModel([r11, r12, r13], sources)

# Gauge B has a measurement error standard deviation of 0.6 m³/s.
gauge = Site(r11, 6; name="B")
observations = [Observation(gauge, range(DateTime(2026, 6, 1, 2),
step=Hour(1), length=4), [8.0, 8.1, 8.0, 18.2], 0.6)]

outlet = Site(r11, 8)
targets = [Target(outlet, range(DateTime(2026, 6, 1, 5), step=Minute(15), length=12))]

fitted = condition(model, observations)
predictions = predict(fitted, targets)
```


## Usage

### River definition

A `RiverModel` is defined by reaches and sources. The spatial
discretisation per reach is controlled by `n_delay`.

#### Reaches
A _reach_ is a river segment with a unique ID, a length in kilometres, and a routing model. Set `to` to the ID of the next reach downstream. Several tributaries can flow into the same reach. Every downstream ID must refer to a reach in the model, and every path must end at an outlet (`to=nothing`).

Currently three different routing models are defined, differing how a pulse spreads as it travels.

- `FixedSpeed` shifts the pulse in time and preserves its shape.
- `GammaRouting` uses a gamma distribution of travel times. Increasing `scale_h` broadens the pulse.
- `AdvectionDiffusion` models spreading by longitudinal diffusion. Increasing `diffusivity_km2_h` broadens the pulse.

#### Inflows

- Use `PointSource` for water entering at a single site.
- Use `DiffusiveSource` for water entering uniformly along a reach, such as groundwater inflow.

Both source types require a mean and a temporal covariance kernel.
Supply the mean as a constant or a function of time in hours.


### Condition on observations and predict discharge

Each gauge and prediction site can have its own sampling times. Pass a vector
or range of Julia `DateTime` values. Use a consistent time zone across sites
because `DateTime` has no time zone information.

1. Create one `Observation` per gauge series, with one discharge value per time.
2. Create a `Target` for each prediction site and its requested times.
3. Fit the model with `fitted = condition(model, observations)`.
4. Call `predict(fitted, targets)` to get the forecasts.

Each prediction `p` preserves the requested timestamp in `p.time`.
Its mean `p.mean` and standard deviation `p.sd` are in m³/s.

Routing delays and kernel length scales are always in hours. Source mean
functions and kernels receive fractional hours since the Unix epoch
(`DateTime(1970, 1, 1)`).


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

All routing parameters must be positive. Wave speeds are in km/h.

### Sources and model

| Constructor | Description |
|---|---|
| `PointSource(site, mean, kernel)` | Inflow at one site, with mean in m³/s and temporal covariance in (m³/s)². |
| `DiffusiveSource(reach, mean, kernel)` | Uniform inflow along a reach, with mean in m³/s/km and temporal covariance in (m³/s/km)². |
| `RiverModel(reaches, sources; n_delay=32)` | A discharge prior built from a vector of reaches and a vector of sources. Use `model[id]` to look up a reach. |

For a zero mean, pass it explicitly with `PointSource(site, 0.0, kernel)` or
`DiffusiveSource(reach=reach, mean=0.0, kernel=kernel)`.
When migrating older code from `Source` to `PointSource`, supply a mean if the original call omitted it.

The positive integer `n_delay` sets the number of delays used to approximate each travel-time distribution and the number of sections used for each uniform inflow. Increase it to check how sensitive predictions are to these approximations.

### Observations and inference

| Call | Description |
|---|---|
| `Observation(site, time, discharge, error_sd)` | A gauge series with one measurement error standard deviation for all observations. Both `discharge` and `error_sd` are in m³/s. |
| `Target(site, time)` | A prediction request at one site for a vector or range of `DateTime` values. |
| `condition(model, observations)` | Return a discharge model conditioned on a vector of observations. |
| `predict(model, targets)` | Return prior predictions before using any gauge readings. |
| `predict(fitted, targets)` | Return posterior predictions using the fitted model. |
| `predict(model, observations, targets)` | Shorthand for `predict(condition(model, observations), targets)`. |
| `Prediction(site, time, mean, sd)` | The mean and standard deviation of true discharge at one site and time. |
| `logpdf(model, observations)` | Return the joint log marginal likelihood of the gauge observations, including measurement error. |

The model with a uniform lateral inflow assigns a higher probability density to these four observations. To compare forecast accuracy, evaluate predictions against observations withheld from both models.

### Random realizations


```julia
prior_draw = rand(model, targets)
posterior_draws = rand(fitted, targets, 100)
```


### Prior covariance

`RiverGP.RiverKernel(model)` returns the prior covariance kernel. It works with `KernelFunctions.jl` and `AbstractGPs.jl`.

Use one time per target when evaluating the kernel. This example calculates the covariance between gauge B at 05:00 and the outlet at 06:30, then builds the covariance matrix for both sites and times.

```julia
k = RiverGP.RiverKernel(model)
a = Target(gauge, [last(readings)])
b = Target(outlet, [last(readings) + Minute(90)])
covariance = k(a, b)
K = kernelmatrix(k, [a, b])
```

The entries of `K` are in (m³/s)² and exclude measurement error.

## Reference

- Ver Hoef, J. M., Peterson, E., & Theobald, D. (2006). [Spatial statistical models that use flow and stream distance](https://doi.org/10.1007/s10651-006-0022-8). *Environmental and Ecological Statistics*, 13, 449–464.
- Skøien, J. O., & Blöschl, G. (2007). [Spatiotemporal topological kriging of runoff time series](https://doi.org/10.1029/2006WR005760). *Water Resources Research*, 43, W09419.
- Paiva, R. C. D., Durand, M. T., & Hossain, F. (2015). [Spatiotemporal interpolation of discharge across a river network by using synthetic SWOT satellite data](https://doi.org/10.1002/2014WR015618). *Water Resources Research*, 51, 430–449.
