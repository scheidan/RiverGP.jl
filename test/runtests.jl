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
        (id=:left, length_km=5.0, to=:outlet, routing=FixedSpeed(speed_kmh=2)),
        (id=:right, length_km=2.0, to=:outlet, routing=FixedSpeed(speed_kmh=1)),
        (id=:outlet, length_km=1.0, to=nothing, routing=GammaRouting(speed_kmh=1, scale_h=1)),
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
        invalid = [reaches; (id=:unused, length_km=1.0, to=nothing, routing=unsupported)]
        @test_throws ArgumentError RiverKernel(invalid, sources)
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
        reaches = (a=(km=2.0, to=:b, routing=model), b=(km=3.0, to=nothing, routing=model))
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
    # Exercise column tables as well as vectors of rows. The downstream target
    # one travel hour later receives the same latent discharge as the gauge.
    reaches = (id=["r"], to=[missing], length_km=[5.0], routing=[FixedSpeed(speed_kmh=2)])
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
    @test_throws ArgumentError RiverModel(merge(reaches, (to=["r"],)), sources; mean_flow=0)
    @test_throws ArgumentError RiverModel(merge(reaches, (to=["other"],)), sources; mean_flow=0)
end
