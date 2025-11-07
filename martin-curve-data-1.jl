#   Read CSV from CE cruise data and fit Martin curves.

# import Pkg; Pkg.add("DataFrames")
# Pkg.add("CSV")
# Pkg.add("CategoricalArrays")
# Pkg.add("Missings")
# Pkg.add("MCMCChains")
using DataFrames, CSV
using Turing, StatsPlots, Distributions, Random, Plots
using CategoricalArrays, Statistics, MCMCChains, MCMCDiagnosticTools
using Missings

df = CSV.read("/Users/airwin/Dropbox/Zoe share/data workshop MUN 2025-06/z clustering/martin-curve.csv", 
    DataFrame, missingstring="NA");
df[1:3,:]

#   Drop surface mixed layer where attenuation model not applicable

df1 = filter(:depth_m => x -> x >= 100, df);

@model function martin_hierarchical(flux, depth, group_ids, n_groups; pooling_strength = 0.5)
    # weak pooling is pooling_strength = 2.0, strong pooling use 0.1
    # Hyperpriors
    μ_b ~ Normal(0.5, 1.0)
    # σ_b ~ Exponential(1.0)
    σ_b ~ Truncated(Cauchy(0, pooling_strength), 0, Inf)

    # Hyperpriors for F₀    
    μ_F0 ~ LogNormal(0.0, 1.0)    
    # σ_F0 ~ Exponential(1.0)
    σ_F0 ~ Truncated(Cauchy(0, pooling_strength), 0, Inf)
    
    # Group-level parameters
    b = Vector{Real}(undef, n_groups)
    F0 = Vector{Real}(undef, n_groups)
    for i in 1:n_groups
        b[i] ~ Normal(μ_b, σ_b)
        F0[i] ~ LogNormal(log(μ_F0), σ_F0)
    end

    z0 = 100.0  # Reference depth

    # Observation model
    for i in 1:length(flux)
        pred_flux = F0[group_ids[i]] * (depth[i] / z0)^(-b[group_ids[i]])
        flux[i] ~ Normal(pred_flux, 0.1)  # Observation noise
    end
end

#   Drop missing data from response to prepare data for analysis.

df2 = dropmissing(df1, :station);
df2 = dropmissing(df2, :v_dna_ug_l);


df2.group_id = categorical(df2.station)
# group_ids = convert(Vector{Int}, df.group_id)
group_ids = CategoricalArrays.levelcode.(df2.group_id)
n_groups = length(levels(df2.group_id))

# Define model
# model = martin_hierarchical(df.tpc_u_m, df.depth_m, group_ids, n_groups);
model = martin_hierarchical(df2.v_dna_ug_l, df2.depth_m, group_ids, n_groups);

size(df2)

chain = sample(model, NUTS(), MCMCThreads(), 2000, 6)

rhat(chain)

ess(chain)

params = names(chain)

# Filter only those starting with "b"
f0_params = filter(p -> startswith(string(p), "b["), params)
push!(f0_params, Symbol(:µ_b))
# Step 2: Sort by posterior mean
means = [mean(chain[Symbol(p)]) for p in f0_params]
sorted_f0_params = f0_params[sortperm(means)]

# Plot forestplot for F0 parameters
forestplot(chain, sorted_f0_params; hpd_val = [0.05, 0.5], ordered = false)


# Filter only those starting with "F0"
f0_params = filter(p -> startswith(string(p), "F0["), params)
push!(f0_params, Symbol(:µ_F0))
# Step 2: Sort by posterior mean
means = [mean(chain[Symbol(p)]) for p in f0_params]
sorted_f0_params = f0_params[sortperm(means)]

# Plot forestplot for F0 parameters
forestplot(chain, sorted_f0_params; hpd_val = [0.05, 0.5], ordered = false)


# Function to summarize posterior for selected parameters
function summarize_posteriors(chain::Chains, params::Vector{Symbol})
    summary_data = DataFrame(Parameter = String[], Mean = Float64[], StdDev = Float64[],
                             Median = Float64[], Lower95 = Float64[], Upper95 = Float64[])
    for p in params
        samples = chain[p].data  # Extract samples for parameter
        mean_val = mean(samples)
        std_val = std(samples)
        median_val = median(samples)
        lower_95 = quantile(samples, [0.025])[1]
        upper_95 = quantile(samples, [0.975])[1]
        push!(summary_data, (string(p), mean_val, std_val, median_val, lower_95, upper_95))
    end
    return summary_data
end

# Example usage:
# summary_table = summarize_posteriors(chain, f0_params)
summary_table = summarize_posteriors(chain, params)

println(summary_table)

quantile(chain[:µ_b].data, [0.025])[1]

#   Carbon POC

df2 = dropmissing(df1, :station);
df2 = dropmissing(df2, :tpc_u_m);
df2.group_id = categorical(df2.station)
# group_ids = convert(Vector{Int}, df.group_id)
group_ids = CategoricalArrays.levelcode.(df2.group_id)
n_groups = length(levels(df2.group_id))

# Define model
# model = martin_hierarchical(df.tpc_u_m, df.depth_m, group_ids, n_groups);
model2 = martin_hierarchical(df2.tpc_u_m, df2.depth_m, group_ids, n_groups);
chain2 = sample(model2, NUTS(), MCMCThreads(), 2000, 6)

rhat(chain2)
# ess(chain2)

params = names(chain2)
# Filter only those starting with "b"
f0_params = filter(p -> startswith(string(p), "b["), params)
push!(f0_params, Symbol(:µ_b))
# Step 2: Sort by posterior mean
means = [mean(chain2[Symbol(p)]) for p in f0_params]
sorted_f0_params = f0_params[sortperm(means)]

# Plot forestplot for F0 parameters
forestplot(chain2, sorted_f0_params; hpd_val = [0.05, 0.5], ordered = false)


summary_table2 = summarize_posteriors(chain2, params)
println(summary_table2)

#   Uncertainty in attenuation exponent for TPC is huge...

#   RNA

df2 = dropmissing(df1, :station);
df2 = dropmissing(df2, :v_rna_ug_l);
df2.group_id = categorical(df2.station)
# group_ids = convert(Vector{Int}, df.group_id)
group_ids = CategoricalArrays.levelcode.(df2.group_id)
n_groups = length(levels(df2.group_id))

# Define model
model3 = martin_hierarchical(df2.v_rna_ug_l, df2.depth_m, group_ids, n_groups);
chain3 = sample(model3, NUTS(), MCMCThreads(), 2000, 6)

rhat(chain3)

params = names(chain3)
# Filter only those starting with "b"
f0_params = filter(p -> startswith(string(p), "b["), params)
push!(f0_params, Symbol(:µ_b))
# Step 2: Sort by posterior mean
means = [mean(chain3[Symbol(p)]) for p in f0_params]
sorted_f0_params = f0_params[sortperm(means)]

# Plot forestplot for F0 parameters
forestplot(chain3, sorted_f0_params; hpd_val = [0.05, 0.5], ordered = false)


summary_table3 = summarize_posteriors(chain3, params)
println(summary_table3)