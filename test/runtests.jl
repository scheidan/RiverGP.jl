using Test
import Distributions
using Distributions: cdf
using Statistics: mean, var
using KernelFunctions: ExponentialKernel, with_lengthscale, kernelmatrix
using LinearAlgebra: Symmetric, eigmin

using RiverGP
using Distributions: Gamma, quantile
using RiverGP: travel_time, route_delays, source_delays

@testset "Discharge from two independent sources" begin
    # A enters partway along the left branch. B enters at the right headwater.
    # Gamma shape and scale both equal one over the 1 km outlet reach.
    reaches = [
        Reach(:left; length_km=5.0, to=:outlet, routing=FixedSpeed(speed_kmh=2)),
        Reach(:right; length_km=2.0, to=:outlet, routing=FixedSpeed(speed_kmh=1)),
        Reach(:outlet; length_km=1.0, to=nothing, routing=GammaRouting(speed_kmh=1, scale_h=1)),
    ]
    left, right, outlet = reaches
    sites = Dict(:upstream => Site(left, 0), :a => Site(left, 1), :b => Site(right, 0),
                 :junction => Site(outlet, 0), :downstream => Site(outlet, 1))
    ca = 4.0 * with_lengthscale(ExponentialKernel(), 1.0)
    cb = 9.0 * with_lengthscale(ExponentialKernel(), 3.0)
    sources = [Source(site=sites[:a], kernel=ca), Source(site=sites[:b], kernel=cb)]
    n = 32
    k = RiverKernel(reaches, sources; n_delay=n)
    delays = [-log1p(-(i - 0.5) / n) for i in 1:n]
    at(site, time) = Target(sites[site], [time])

    @test k(at(:upstream, 0), at(:a, 0)) == 0
    @test k(at(:a, 0), at(:b, 0)) == 0
    @test k(at(:a, 0), at(:junction, 2)) ≈ ca(0, 0)
    @test k(at(:junction, 2), at(:junction, 5)) ≈ ca(0, 3) + cb(0, 3)
    @test k(at(:a, 0), at(:downstream, 3)) ≈ mean(ca(0, 1 - u) for u in delays)
    at_junction(h) = ca(0, h) + cb(0, h)
    after_spreading(h) = mean(at_junction(h + u - v) for u in delays, v in delays)
    for h in 0:3
        @test k(at(:downstream, 0), at(:downstream, h)) ≈ after_spreading(h)
    end
    @test after_spreading(0) < at_junction(0)
    @test after_spreading(1) / after_spreading(0) > at_junction(1) / at_junction(0)
    inputs = [at(s, t) for s in keys(sites) for t in 0:3]
    K = kernelmatrix(k, inputs)
    @test kernelmatrix(RiverKernel(reaches=reaches, sources=sources, n_delay=n), inputs) ≈ K
    @test K ≈ K'
    @test eigmin(Symmetric(K)) >= -1e-10

    # A time-varying lateral inflow and a constant tributary mean add at the junction.
    pulse(t) = 6.0 * exp(-t^2)
    inflows = [Source(sites[:a], pulse, ca), Source(site=sites[:b], mean=8.0, kernel=cb)]
    model = RiverModel(reaches, inflows; n_delay=n)
    @test kernelmatrix(RiverKernel(model), inputs) ≈ K
    # Observing the source at its prior mean isolates the routed mean in predictions.
    fit = condition(model, [Observation(sites[:a], [0], [pulse(0)], 0.5)])
    targets = [at(:upstream, 0), at(:a, 0), at(:b, 0), at(:junction, 2), at(:downstream, 3)]
    expected = [0, pulse(0), 8, 8 + pulse(0), 8 + mean(pulse(1 - u) for u in delays)]
    @test [p.mean for p in predict(fit, targets)] ≈ expected

    # A reading 2 m³/s above the total prior mean updates only connected targets.
    fit = condition(model, [Observation(sites[:a], [0], [pulse(0) + 2], 0.5)])
    rows = predict(fit, [at(:junction, 2), at(:b, 0)])
    @test rows[1].mean ≈ 8 + pulse(0) + 2 * 4 / 4.25
    @test rows[2].mean ≈ 8
    # A later fit uses the current sources. An earlier fit keeps its own routing cache.
    pop!(model.sources)
    @test only(predict(fit, [at(:b, 0)])).mean ≈ 8
    refit = condition(model, [Observation(sites[:a], [0], [pulse(0)], 0.5)])
    @test only(predict(refit, [at(:b, 0)])).mean == 0
    for invalid in (Inf, NaN, missing)
        @test_throws ArgumentError Source(sites[:a], invalid, ca)
    end
    bad_model = RiverModel(reaches, [Source(sites[:a], t -> Inf, ca)])
    @test_throws ArgumentError condition(bad_model, [Observation(sites[:a], [0], [10], 0.5)])
    for unsupported in (identity, Gamma(1, 1), 1.0)
        @test_throws ArgumentError Reach(:unused; length_km=1.0, to=nothing, routing=unsupported)
    end
end

@testset "Travel-time laws and reach subdivision" begin
    fixed = FixedSpeed(speed_kmh=4)
    gamma = GammaRouting(speed_kmh=4, scale_h=0.25)
    diffusion = AdvectionDiffusion(speed_kmh=4, diffusivity_km2_h=2)
    @test travel_time(fixed, 2) + travel_time(fixed, 3) == travel_time(fixed, 5) == 1.25
    @test Distributions.params(travel_time(gamma, 5)) == (5.0, 0.25)
    @test Distributions.params(travel_time(diffusion, 5)) == (1.25, 6.25)
    for model in (gamma, diffusion)
        a, b, whole = travel_time.(Ref(model), (2.0, 3.0, 5.0))
        @test mean(whole) ≈ mean(a) + mean(b)
        @test var(whole) ≈ var(a) + var(b)
        # Compare CDFs directly by integrating P(B ≤ t - A) over A.
        samples = [quantile(a, (i - 0.5) / 512) for i in 1:512]
        for t in (0.5, 1.25, 2.0)
            @test mean(cdf(b, t - u) for u in samples) ≈ cdf(whole, t) atol=1e-4
        end
    end

    # At the demo resolution, compare routed unit-height pulses hourly and
    # between hours after splitting a 5 km reach into 2 km and 3 km.
    for model in (fixed, gamma, diffusion)
        a = Reach(:a; to=:b, length_km=2, routing=model)
        b = Reach(:b; to=nothing, length_km=3, routing=model)
        split = source_delays(Site(a, 0), Site(b, 3), RiverModel([a, b], Source[]), 32)
        whole = route_delays([0.0], travel_time(model, 5.0), 32)
        for t in 0:0.25:4
            pulse(delays) = mean(exp(-abs(t - u)) for u in delays)
            @test pulse(split) ≈ pulse(whole) atol=0.01
        end
    end
    for invalid in (0, -1, NaN, Inf)
        @test_throws ArgumentError FixedSpeed(speed_kmh=invalid)
        @test_throws ArgumentError GammaRouting(speed_kmh=1, scale_h=invalid)
        @test_throws ArgumentError AdvectionDiffusion(speed_kmh=1, diffusivity_km2_h=invalid)
    end
end

@testset "Condition once and predict at new positions" begin
    # One hour downstream the target receives the same latent discharge as the gauge.
    reaches = [Reach("r"; to=nothing, length_km=5.0, routing=FixedSpeed(speed_kmh=2))]
    sources = [Source(Site(only(reaches), 0), t -> 10.0 + t, 4.0 * ExponentialKernel())]
    model = RiverModel(reaches, sources)
    station = Site(only(reaches), 0)
    readings = [Observation(station, [0], [14], 0.5)]
    fit = condition(model, readings)
    target = Target(site=Site(only(reaches), 2), time=[1])
    expected = 10 + 4 * 4 / 4.25
    row = only(predict(fit, [target]))
    @test row.mean ≈ expected
    @test row.sd ≈ sqrt(4 - 16 / 4.25)
    @test row.site == Site(only(reaches), 2)
    @test row.site.name === nothing
    @test only(predict(fit, [Target(station, [0])])).mean ≈ expected
    @test all(x -> x == row, predict(fit, [target, target]))
    @test predict(fit, Target[]) isa Vector{<:Prediction}
    @test isempty(predict(fit, typeof(target)[]))

    # A second instrument at the same site has its own measurement error.
    push!(readings, Observation(station, [0], [12], 1.0))
    result = only(predict(condition(model, reverse(readings)), [target]))
    precision = 1/4 + 1/0.5^2 + 1/1.0^2
    @test result.mean ≈ 10 + (4/0.5^2 + 2/1.0^2) / precision
    @test result.sd ≈ sqrt(1/precision)
    in_order = only(predict(condition(model, readings), [target]))
    @test result.mean ≈ in_order.mean
    @test result.sd ≈ in_order.sd

    @test_throws ArgumentError condition(model, Observation[])
    tuple_readings = [(site=station, time=0, discharge=14, error_sd=0.5)]
    @test_throws MethodError condition(model, tuple_readings)
    @test_throws MethodError condition(model, [(site=station, error_sd=0.5)], tuple_readings)
    noiseless = condition(model, [Observation(station, [0], [14], 0.0)])
    exact = only(predict(noiseless, [Target(station, [0])]))
    @test exact.mean ≈ 14
    @test exact.sd ≈ 0 atol=1e-7

    foreign = Reach(id="unknown", to=nothing, length_km=5, routing=FixedSpeed(speed_kmh=2))
    @test_throws ArgumentError predict(fit, [Target(Site(foreign, 0), [0])])
end

@testset "Reach, RiverModel and Site" begin
    routing = FixedSpeed(speed_kmh=2)
    reach(id, to; length_km=5) = Reach(id; to, length_km, routing)
    upper, lower = reach(:upper, :lower), reach(:lower, nothing; length_km=3)
    reaches = [upper, lower]
    model = RiverModel(reaches, Source[])
    @test !hasproperty(model, :kernel)
    @test model[:upper] === upper
    @test model.reaches[:upper] === upper
    @test isempty(model.sources)
    @test model.n_delay == 32
    n_delay = Int32(8)
    @test RiverModel(reaches, Source[]; n_delay).n_delay == n_delay
    @test_throws ArgumentError RiverModel(reaches, Source[]; n_delay=0)
    @test Set(r.id for r in model) == Set([:upper, :lower])
    @test repr(model) == "RiverModel(2 reaches, 1 outlet)"
    @test occursin(":upper → :lower", repr(MIME"text/plain"(), model))
    @test occursin("outlet, 3.0 km", repr(lower))
    @test occursin("5.0 km", repr(Site(upper, 5)))
    @test reach(:outlet, missing).to === nothing

    @test isempty(RiverModel(Reach[], Source[]))
    @test_throws ArgumentError RiverModel([upper, lower, lower], Source[])
    @test_throws ArgumentError RiverModel([upper], Source[])
    @test_throws ArgumentError RiverModel([lower, reach(:self, :self)], Source[])
    @test_throws ArgumentError RiverModel([lower, reach(:a, :b), reach(:b, :a)], Source[])
    @test_throws ArgumentError reach(missing, nothing)
    @test_throws ArgumentError Reach(:r; to=nothing, length_km=1, routing=identity)
    for bad in (0, -1, Inf, NaN)
        @test_throws ArgumentError reach(:r, nothing; length_km=bad)
    end

    @test Site(model[:upper], 0) == Site(upper, 0.0)
    @test Site(upper, 5).km == upper.length_km
    @test !applicable(Site, model, :upper, 0)
    @test !applicable(Site, :upper, 0)
    @test !applicable(RiverModel, (id=[:r], to=[nothing], length_km=[5], routing=[routing]), Source[])
    for bad in (-0.1, 5.1, Inf, NaN, missing)
        @test_throws ArgumentError Site(upper, bad)
    end

    source = Site(upper, 0)
    gauge = Site(upper, 4; name="Mill Bridge")
    target = Site(lower, 1; name=:Outlet)
    @test isnothing(source.name)
    @test target.name == "Outlet"
    @test occursin("Mill Bridge", repr(gauge))
    same_location = Site(upper, 4)
    @test same_location == gauge
    @test Dict(gauge => 10.0)[same_location] == 10.0
    inflow = Source(source, 10.0, 4.0 * ExponentialKernel())
    @test inflow.site == source
    @test inflow.kernel(0.0, 0.0) ≈ 4.0
    @test_throws ArgumentError Source(source, 4.0)
    model = RiverModel(reaches=reaches, sources=[inflow])
    obs = Observation(site=gauge, time=[0], discharge=[14], error_sd=0.5)
    readings = [obs]
    fit = condition(model, readings)
    x = Target(site=target, time=[1.0])
    @test fit.kernel(Target(gauge, [0.0]), x) ≈ 4.0
    row = only(predict(fit, [x]))
    @test row isa Prediction
    @test Prediction(site=target, time=row.time, mean=row.mean, sd=row.sd) == row
    tuple_source = (site=source, kernel=inflow.kernel)
    @test_throws MethodError RiverModel(reaches, [tuple_source])
    @test_throws MethodError RiverKernel(reaches, [(reach=:upper, km=0, kernel=inflow.kernel)])
    for point in ((site=target, time=1.0), (reach=:lower, km=1.0, time=1.0))
        @test_throws MethodError predict(fit, [point])
        @test_throws MethodError fit.kernel(point, x)
        @test_throws MethodError fit.kernel(x, point)
    end
    @test Prediction(site=gauge, time=0, mean=10, sd=-1).sd == -1
    @test Observation(site=gauge, time=[0], discharge=[10], error_sd=-1).error_sd == -1
    @test_throws ArgumentError Source(site=source, kernel=nothing)
    @test_throws ArgumentError Site(reach=upper, km=6)
    @test row.site == target
    @test row.site.name == target.name
    @test row.time == 1.0
    @test (obs.site, obs.time, obs.discharge, obs.error_sd) == (gauge, [0.0], [14.0], 0.5)
    @test occursin("Mill Bridge", repr(obs))
    @test Observation(gauge, [-1.5], [0], 0).time == [-1.5]
    @test fit.kernel(obs, x) ≈ 4.0
    @test kernelmatrix(fit.kernel, [obs])[1,1] ≈ 4.0
    @test predict(fit, [obs]) == predict(fit, [Target(gauge, [0])])
    @test only(predict(fit, [row])) == row
    @test row.mean ≈ 10 + 16/4.25
    @test row.sd ≈ sqrt(4 - 16/4.25)

    outside = Site(reach(:lower, nothing; length_km=10), 8)
    @test_throws ArgumentError RiverKernel(reaches, [Source(outside, ExponentialKernel())])
    @test_throws ArgumentError predict(fit, [Target(outside, [0])])
    @test_throws ArgumentError condition(model, [Observation(outside, [0], [14], 0.5)])
end

@testset "Joint log likelihood of gauge readings" begin
    reach = Reach(:main; to=nothing, length_km=4, routing=FixedSpeed(speed_kmh=2))
    head, bridge = Site(reach, 0), Site(reach, 2)
    source = Source(head, t -> 10.0 + t, 4.0 * ExponentialKernel())
    model = RiverModel([reach], [source])

    obs = Observation(head, [0], [12], 0.5)
    @test logpdf(model, [obs]) ≈ Distributions.logpdf(Distributions.Normal(10, sqrt(4.25)), 12)

    # At hour 1 the bridge sees the same source flow as the head at hour 0.
    # Only the diagonal includes the independent measurement variances.
    readings = [Observation(head, 0:1, [12, 9], 0.5), Observation(bridge, [1], [13], 1.0)]
    c = 4 * exp(-1)
    covariance = [4.25 c 4.0; c 4.25 c; 4.0 c 5.0]
    expected = Distributions.MvNormal([10.0, 11.0, 10.0], covariance)
    ll = Distributions.logpdf(expected, [12.0, 9.0, 13.0])
    @test logpdf(model, readings) ≈ ll
    @test logpdf(model, reverse(readings)) ≈ ll
    @test_throws ArgumentError logpdf(model, Observation[])
    @test_throws ArgumentError logpdf(model, [Observation(head, [0], [NaN], 0.5)])
    pop!(readings[1].discharge)
    @test_throws ArgumentError logpdf(model, readings)
end

@testset "Gauge series and prediction time grids" begin
    reach = Reach(:main; to=nothing, length_km=4, routing=FixedSpeed(speed_kmh=2))
    head, bridge = Site(reach, 0), Site(reach, 2; name="Bridge")
    model = RiverModel([reach], [Source(head, 10.0, ExponentialKernel())])
    gauges = [Observation(head, 0:2, [11, 9, 14], 0.5),
              Observation(bridge, [1.5, 3], [13, 12], 0.2)]
    targets = [Target(bridge, [3, 1, 3]), Target(head, 0:1)]
    singles = [Observation(o.site, [t], [y], o.error_sd) for o in gauges for (t, y) in zip(o.time, o.discharge)]
    single_targets = [Target(g.site, [t]) for g in targets for t in g.time]

    @test gauges[1].time == [0.0, 1.0, 2.0]
    @test gauges[1].discharge == [11.0, 9.0, 14.0]
    gauge_points = [Target(o.site, [t]) for o in gauges for t in o.time]
    fit = condition(model, gauges)
    @test kernelmatrix(fit.kernel, gauge_points) == kernelmatrix(fit.kernel, singles)
    rows = predict(fit, targets)
    @test rows == predict(condition(model, singles), single_targets)
    @test [p.time for p in rows] == [3, 1, 3, 0, 1]
    @test [p.site.name for p in rows] == ["Bridge", "Bridge", "Bridge", nothing, nothing]
    @test length(predict(fit, gauges)) == 5
    @test isempty(predict(fit, [Target(head, Float64[])]))
    @test_throws ArgumentError condition(model, [Observation(head, [], [], 0.5)])
    @test_throws ArgumentError condition(model, [Observation(head, [0, 1], [14], 0.5)])
    @test_throws ArgumentError condition(model, [Observation(head, [0], [Inf], 0.5)])
    pop!(gauges[1].discharge)
    @test_throws ArgumentError condition(model, gauges)
end
