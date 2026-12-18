"""
Estimate discharge on a downstream river network. Use [`RiverModel`](@ref) to
specify reaches and flow sources, [`condition`](@ref) to
incorporate gauge readings, and [`predict`](@ref) to query a location and time.
Distances are measured in kilometres downstream from the head of each reach.
"""
module RiverGP

import AbstractGPs
using Distributions: Gamma, InverseGaussian, quantile
import KernelFunctions

export Reach, Site, Source, Observation, Target, Prediction
export FixedSpeed, GammaRouting, AdvectionDiffusion, RiverKernel, RiverModel, condition, predict

include("routing.jl")
include("network.jl")
include("points.jl")
include("model.jl")
include("kernel.jl")
include("regression.jl")

end
