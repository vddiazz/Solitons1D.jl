using LinearAlgebra
using Serialization
using JLD2
using SpecialFunctions
using ProgressMeter
using Base.Threads
using LoopVectorization
using Interpolations
using LsqFit
using Statistics

### analsis of models

function period_moduli(path::String,model::String,moduli::String,dt::Float64,dx::Float64,vs::Array{Float64})

	T = zeros(Float64, length(vs))

	N = Int64(150/dt)
	
	println()
	@showprogress 1 "Computing times..." for (idx,vin) in enumerate(vs)

		ts = Float64[]
		a = npzread("$(path)/a_v=$(-vin)_dt=$(dt)_dx=$(dx).npy")

		for t in 2:N-1
			if a[t-1] > a[t] && a[t+1] > a[t] && a[t] < 0
				push!(ts,t*dt)  
			end
		end

		if length(ts) >= 2
			T[idx] = ts[2]-ts[1]
		else
			T[idx] = 333e-7
		end
	end

	return T

end

function period_ff(path::String,model::String,dt::Float64,dx::Float64,vs::Array{Float64})

	T = zeros(Float64, length(vs))

	N = Int64(150/dt)

	println()
	@showprogress 1 "Computing times..." for (idx,vin) in enumerate(vs)

		ts = Float64[]
		f = npzread("$(path)/kak_ff_origin_v=$(vin).npy")

		for t in 2:N-1
			if f[t-1] > f[t] && f[t+1] > f[t] && f[t] < 0
				push!(ts,t*dt)  
			end
		end

		if length(ts) >= 2
			T[idx] = ts[2]-ts[1]
		else
			T[idx] = 333e-7
		end
	end

	return T

end

clean(x) = (x isa Real && !isfinite(x)) ? nothing : x

function omega_flight_shape(a::Array{Float64},B::Array{Float64})

	omega_0 = sqrt(3)

	dt = 0.0005
	N = length(a)	

	t_vals = collect(0:dt:150-dt)

	# extract slice
	
	ts = Int64[]

	for t in 2:N
		if a[t-1]*a[t] < 0
			push!(ts,t)
		end
	end

	if length(ts) > 2

		ti = ts[2]
		tf = ts[3]
			
		# slice arrays

		t_slice = t_vals[ti:tf] .- ti*dt
		B_slice = B[ti:tf]

		# fit
			
		model(t_slice,coef) = coef[1] .+ coef[2].*t_slice .+ coef[3].*cos.(coef[4].*t_slice .+ coef[5])
		   
		# checks
		#m  = (t_vals .>= ti*dt) .& (t_vals .<= tf*dt)
		#println()
		#println("npts = ", count(m), "  length = ", tf*dt - ti*dt, "  periods ≈ ", (tf*dt - ti*dt)/(2*pi/1.66))
		#println("extrema of B: ", extrema(B[m]), "  any NaN: ", any(!isfinite, B[m]))
		#println() 

		best = nothing
		for omega_test in (0.8*omega_0, omega_0, 1.2*omega_0), phi_test in (0, pi/2, pi, 3*pi/2)
			f = curve_fit(model, t_slice, B_slice, [mean(B_slice), 0.0, (maximum(B_slice)-minimum(B_slice))/2, omega_test, phi_test])
			(best === nothing || sum(f.resid.^2) < sum(best.resid.^2)) && (best = f)
		end

		p  = best.param
		se = try stderror(best) catch; fill(NaN, 5) end

		results = Dict(
			"B0"    => clean(p[1]), "B0_err"    => clean(se[1]),
			"B1"    => clean(p[2]), "B1_err"    => clean(se[2]),
			"B2"    => clean(p[3]), "B2_err"    => clean(se[3]),
			"omega" => clean(p[4]), "omega_err" => clean(se[4]),
			"phi"   => clean(p[5]), "phi_err"   => clean(se[5]),
		)

	else
		results = Dict(
        	"B0"    => 0., "B0_err"    => 0.,
        	"B1"    => 0., "B1_err"    => 0.,
        	"B2"    => 0., "B2_err"    => 0.,
        	"omega" => 0., "omega_err" => 0.,
        	"phi"   => 0., "phi_err"   => 0.,
 		)
	end
			
	return results

end

function find_bounces(a::Array{Float64})
	
	N = length(a)

	ts = []
	for t in 2:N-1
		if a[t] < 0 && a[t-1] > a[t] && a[t+1] > a[t] && a[t] < 0 # below 0 to avoid oscillations
			push!(ts,t)
		end
	end

	# average velocity to check that it is positive to avoid long collisions

	return ts
end

# approximate v_crit using shooting method (bisection)
function shoot_vcrit(v_lo::Float64,v_hi::Float64,type::String,model::String,moduli::String,space::Array{Float64},time::Array{Float64})

	# initial guess
	incs_lo = incs_gen(model,moduli,v_lo)
	incs_hi = incs_gen(model,moduli,v_hi)

	# choose RK4 to use from number of moduli
	l = "$(Int64(length(incs_lo)/2))"
	RK4_nm = Dict(
    	"2" => moduli_RK4_nm2,
    	"3" => moduli_RK4_nm3,
		"4" => moduli_RK4_nm4
	)

	a_lo = first(RK4_nm[l](type,model,moduli,incs_lo,space,time)) 
	a_hi = first(RK4_nm[l](type,model,moduli,incs_hi,space,time))

	# check on initial guess
	
	ts_lo = find_bounces(a_lo)
	ts_hi = find_bounces(a_hi)

	ok_lo = false; ok_hi = false
	if length(ts_lo) >= 2
		ok_lo = true
    end
	if length(ts_hi) == 1
		ok_hi = true
	end

	if ok_lo && ok_hi
		println("Valid initial guess. Continuing...")
	else
		println("ERROR: Invalid initial guess")
		return
	end

	# bisection loop

	max_nit = 5

	v_bis_vals = zeros(Float64, max_nit)

	nit = 1
	while nit <= max_nit

		v_bis = (v_lo+v_hi)/2.

		# find minima of bisection
		incs_bis = copy(incs); incs_bis[2] = v_bis

		a_bis = first(RK4_nm[l](type,model,moduli,incs_bis,space,time)) 

		ts_bis = find_bounces(a_bis)

		# choose new limits
		if length(ts_bis) == 1
			v_hi = v_bis
		elseif length(ts_bis) >= 2
			v_lo = v_bis
		end
	
		# save and update
		v_bis_vals[nit] = v_bis

		nit += 1
	end

    println("v_crit = $((v_lo+v_hi)/2)")

	return v_bis_vals
end	

function kak_origin_vals(path::String,model::String,moduli::String,moduli_labels::Array{String},dt::Float64,dx::Float64,out::String)

    x0 = 0.0 # center of mass

    vs = round.(collect(0.1:0.0005:0.3); digits=4)

    n_moduli = length(moduli_labels)

    t0 = 0.
    tf = 150.
    N = Int(tf/dt)
    N_sampled = length(1:10:N)

    ###

    M = zeros(Float64, n_moduli,N_sampled)
    fs = zeros(Float64, length(vs),N_sampled)

    @showprogress 1 "Computing..." for (idx,v) in enumerate(vs)
        for i in 1:n_moduli 
            M[i,:] .= npzread("$(path)/$(moduli_labels[i])_v=-$(v)_dt=$(dt)_dx=$(dx).npy")[1:10:N]
        end

        gamma = 1/sqrt(1-v^2)
        
        f = [F_kak(model,moduli,x0,M[:,t],gamma) for t in 1:N_sampled]

        fs[idx,:] .= f

    end

    return fs

end
            

