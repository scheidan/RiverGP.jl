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
    sites = (upstream=(reach=:left, km=0.0), a=(reach=:left, km=1.0),
             b=(reach=:right, km=0.0), junction=(reach=:outlet, km=0.0),
             downstream=(reach=:outlet, km=1.0))
    ca = 4.0 * with_lengthscale(ExponentialKernel(), 1.0)
    cb = 9.0 * with_lengthscale(ExponentialKernel(), 3.0)
    sources = [merge(sites.a, (kernel=ca,)), merge(sites.b, (kernel=cb,))]
    n = 32
    k = RiverKernel(reaches, sources; n_delays=n)
    delays = [-log1p(-(i - 0.5) / n) for i in 1:n]
    at(site, hour) = merge(sites[site], (; hour))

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
    @test K ≈ K'
    @test eigmin(Symmetric(K)) >= -1e-10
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
        reaches = (a=(length_km=2.0, to=:b, routing=model), b=(length_km=3.0, to=nothing, routing=model))
        source = (reach=:a, km=0.0)
        split = source_delays(source, (reach=:b, km=3.0), reaches, 32)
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
    sources = [(reach="r", km=0.0, kernel=4.0 * ExponentialKernel())]
    model = RiverModel(reaches, sources; mean_flow=(site, hour) -> 10.0 + hour)
    gauges = [(id="A", reach="r", km=0, error_sd=0.5), (id="B", reach="r", km=0, error_sd=1.0)]
    readings = [(gauge="A", hour=0, discharge=14)]
    fit = condition(model, gauges, readings)
    target = (reach="r", km=2.0, hour=1.0)
    expected = 11 + 4 * 4 / 4.25
    row = only(predict(fit, [target]))
    @test row.mean ≈ expected
    @test row.sd ≈ sqrt(4 - 16 / 4.25)
    @test only(predict(fit, [merge(target, (site="station label",))])) == row
    @test row.reach == target.reach
    @test only(predict(fit, [merge(target, (km=0.0, hour=0,))])).mean ≈ expected - 1
    @test all(x -> x == row, predict(fit, [target, target]))
    @test isempty(predict(fit, typeof(target)[]))

    push!(readings, (gauge="B", hour=0, discharge=12))
    result = only(predict(condition(model, gauges, reverse(readings)), [target]))
    precision = 1/4 + 1/0.5^2 + 1/1.0^2
    @test result.mean ≈ 11 + (4/0.5^2 + 2/1.0^2) / precision
    @test result.sd ≈ sqrt(1/precision)
    in_order = only(predict(condition(model, gauges, readings), [target]))
    @test result.mean ≈ in_order.mean
    @test result.sd ≈ in_order.sd

    @test_throws ArgumentError predict(fit, [merge(target, (km=10.0,))])
    @test_throws ArgumentError condition(model, gauges, [(gauge="C", hour=0, discharge=1)])
    @test_throws ArgumentError condition(model, [merge(first(gauges), (error_sd=-1,))], readings)
    @test_throws ArgumentError predict(fit, [(reach="unknown", km=0, hour=0)])
end

@testset "Reach, RiverNetwork and Site" begin
    routing = FixedSpeed(speed_kmh=2)
    reach(id, to; length_km=5) = Reach(id; to, length_km, routing)
    upper, lower = reach(:upper, :lower), reach(:lower, nothing; length_km=3)
    network = RiverNetwork([upper, lower])
    @test network[:upper] === upper
    @test Set(r.id for r in network) == Set([:upper, :lower])
    @test repr(network) == "RiverNetwork(2 reaches, 1 outlet)"
    @test occursin(":upper → :lower", repr(MIME"text/plain"(), network))
    @test occursin("outlet, 3.0 km", repr(lower))
    @test occursin("5.0 km", repr(Site(upper, 5)))
    @test reach(:outlet, missing).to === nothing

    @test_throws ArgumentError RiverNetwork(Reach[])
    @test_throws ArgumentError RiverNetwork([upper, lower, lower])
    @test_throws ArgumentError RiverNetwork([upper])
    @test_throws ArgumentError RiverNetwork([lower, reach(:self, :self)])
    @test_throws ArgumentError RiverNetwork([lower, reach(:a, :b), reach(:b, :a)])
    @test_throws ArgumentError reach(missing, nothing)
    @test_throws ArgumentError Reach(:r; to=nothing, length_km=1, routing=identity)
    for bad in (0, -1, Inf, NaN)
        @test_throws ArgumentError reach(:r, nothing; length_km=bad)
    end

    @test Site(network[:upper], 0) == Site(upper, 0.0)
    @test Site(upper, 5).km == upper.length_km
    @test !applicable(Site, network, :upper, 0)
    @test !applicable(Site, :upper, 0)
    @test !applicable(RiverNetwork, (id=[:r], to=[nothing], length_km=[5], routing=[routing]))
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
    means = Dict("Mill Bridge" => 10.0, "Outlet" => 11.0)
    model = RiverModel(network, [(site=source, kernel=4.0 * ExponentialKernel())];
                       mean_flow=(s::Site, h) -> means[s.name])
    gauges = [(site=gauge, error_sd=0.5)]
    readings = [(site=same_location, hour=0, discharge=14)]
    fit = condition(model, gauges, readings)
    x = (site=target, hour=1.0)
    @test model.kernel((site=gauge, hour=0.0), x) ≈ 4.0
    row = only(predict(fit, [x]))
    @test (row.reach, row.km, row.hour) == (:lower, 1.0, 1.0)
    @test row.mean ≈ 11 + 16/4.25
    @test row.sd ≈ sqrt(4 - 16/4.25)

    # Coordinates match the registered gauge even when the reading carries another label.
    same_reading = [(site=Site(upper, 4; name="Bridge"), hour=0, discharge=14)]
    @test only(predict(condition(model, gauges, same_reading), [x])) == row
    @test_throws ArgumentError condition(model, gauges, [(site=target, hour=0, discharge=14)])
    instruments = [(id=:A, site=gauge, error_sd=0.5), (id=:B, site=gauge, error_sd=1.0)]
    @test_throws ArgumentError condition(model, instruments, readings)
    by_id = [(gauge=:A, site=same_location, hour=0, discharge=14)]
    @test only(predict(condition(model, instruments, by_id), [x])) == row
    @test_throws ArgumentError condition(model, instruments, [merge(only(by_id), (site=target,))])

    outside = Site(reach(:lower, nothing; length_km=10), 8)
    @test_throws ArgumentError RiverKernel(network, [(site=outside, kernel=ExponentialKernel())])
    @test_throws ArgumentError condition(model, [(id=:A, site=outside, error_sd=1)], readings)
    @test_throws ArgumentError predict(fit, [(site=outside, hour=0)])
end
