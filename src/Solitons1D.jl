module Solitons1D

using Serialization
using JLD2
using LaTeXStrings
using LinearAlgebra
using NPZ
using Plots
using SpecialFunctions

include("ana.jl")
export period_moduli
export period_ff
export omega_flight_shape
export find_bounces
export shoot_vcrit
export kak_origin_vals

include("ff_dynamics.jl")
export ff_kak
export ff_kakkak
export ff_origin

include("ff_plot.jl")
export ff_anim

include("field.jl")
export F_kink
export U_kink
export F_kak
export U_kak
export W_kak

include("moduli_solve.jl")
export eq_import
export moduli_RK4_m2

export m2_step
export moduli_RK4_nm2
export mkgrid_m2
export m2_step_interp
export FAST_moduli_RK4_nm2

export m3_step
export moduli_RK4_nm3

export m4_step
export moduli_RK4_nm4

export ode_num
export broyden_1d
export broyden_2d
export broyden_3d
export incs_m3
export incs_m4

include("aux.jl")
export energy_m2
export energy_moduli
export pot_kak_m2
export incs_gen

include("aux_interp.jl")
export lip
export spline_1d
export spline_eval
export spline_2d

end
