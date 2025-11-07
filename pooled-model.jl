using Turing, StatsPlots, Distributions, Random

# Example: 3 datasets
depths = [
    [100, 200, 300],
    [100, 250, 400],
    [100, 150, 300]
]

fluxes = [
    [10.0, 6.5, 4.2],
    [9.5, 5.0, 2.8],
    [11.0, 7.8, 3.9]
]

n_groups = length(depths)
z0 = 100.0



@model function hierarchical_martin(depths, fluxes, z0, n_groups)
    # Hyperpriors for group-level distributions
    μ_F0 ~ LogNormal(log(10), 0.5)
    σ_F0 ~ Exponential(1.0)

    μ_b ~ Normal(0.8, 0.3)
    σ_b ~ Exponential(1.0)

    # Group-level parameters
    F0 = Vector{Real}(undef, n_groups)
    b = Vector{Real}(undef, n_groups)

    for j in 1:n_groups
        F0[j] ~ LogNormal(log(μ_F0), σ_F0)
        b[j] ~ Normal(μ_b, σ_b)

        for i in eachindex(depths[j])
            mu = F0[j] * (depths[j][i] / z0)^(-b[j])
            fluxes[j][i] ~ LogNormal(log(mu), 0.2)
        end
    end
end


# sampling

# julia -t 4  # 4 threads
n_chains = 4
n_samples = 1000

model = hierarchical_martin(depths, fluxes, z0, n_groups)
# chain = sample(model, NUTS(), 1000)
chain = sample(model, NUTS(), MCMCThreads(), n_samples, n_chains)

# plot posterior

plot(chain)



# How to Adjust Pooling Strength

# Strong pooling (closer to complete pooling): Use small values for the standard deviation hyperpriors (e.g., σ_F0 ~ Exponential(5.0)), which forces group-level parameters to be similar.
# Weak pooling (closer to no pooling): Use larger values for the standard deviation hyperpriors (e.g., σ_F0 ~ Exponential(0.5)), allowing more variation between groups.
# Adaptive pooling: Let the model infer the appropriate pooling strength by using weakly informative priors (e.g., σ_F0 ~ Exponential(1.0)), which is often a good default.


