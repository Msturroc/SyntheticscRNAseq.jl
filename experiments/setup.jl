# Shared environment bootstrap for the figure / validation scripts.
#
# Activates the experiments environment (experiments/Project.toml) and
# dev-installs the parent SyntheticscRNAseq package into it. The first run
# resolves and downloads the plotting/analysis dependencies and writes a
# Manifest; subsequent runs just activate the (already instantiated) env.
#
# Usage from a script:
#     include(joinpath(@__DIR__, "setup.jl"))            # for experiments/*.jl
#     include(joinpath(@__DIR__, "..", "experiments", "setup.jl"))  # for scripts/*.jl
using Pkg
Pkg.activate(@__DIR__)
if !isfile(joinpath(@__DIR__, "Manifest.toml"))
    Pkg.develop(PackageSpec(path = dirname(@__DIR__)))
    Pkg.instantiate()
end
