"""
Estimate and forecast discharge on a river network using Gaussian process
regression. Define the reaches and inflows with [`RiverModel`](@ref), incorporate
gauge readings with [`condition`](@ref), and estimate discharge at the sites and
times of interest with [`predict`](@ref).

Use `DateTime` timestamps for observations and predictions. Measure
distance in kilometres downstream from the start of each reach, wave speed
in km/h and discharge in m³/s.
"""
module RiverGP

import AbstractGPs
using Dates: DateTime, datetime2unix
import Distributions: logpdf
using Distributions: Gamma, InverseGaussian, quantile
import KernelFunctions
using LinearAlgebra: I, Symmetric, cholesky, diag, issuccess
using Random: AbstractRNG, default_rng

export Reach, Site, PointSource, DiffusiveSource, Observation, Target, Prediction
export FixedSpeed, GammaRouting, AdvectionDiffusion, RiverModel
export logpdf, condition, predict

include("routing.jl")
include("network.jl")
include("points.jl")
include("model.jl")
include("kernel.jl")
include("regression.jl")
include("sampling.jl")

end
