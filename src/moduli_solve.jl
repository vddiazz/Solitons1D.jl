using LinearAlgebra
using Serialization
using JLD2
using SpecialFunctions
using ProgressMeter
using Base.Threads
using LoopVectorization
using Interpolations

### import moduli equations # UNUSED

function eq_import(path::String)
    # path : PATH : path to .txt with expression
    
    # read file
    eq_str = read(path, String)

    # parse
    eq = Meta.parse(eq_str)

    # anonymous function
    eq_f = eval(:((t,a,da,b,db)->$eq))

    return eq_f
end

### 4th-order Runge-Kutta (analytical) # UNUSED

function moduli_RK4_am2(f1,f2,incs,time,out)
    # eq1 : Function : ddm_1 = f1
    # eq2 : Function : ddm_2 = f2
    # incs : Vector{Float64} : initial conditions : [m1_0, dm1_0, m2_0, dm2_0]
    # out : PATH : path to output folder

    # unpacking
    N = time[1]
    dt = time[2]

    x1 = incs[1]
    dx1 = incs[2]
    x2 = incs[3]
    dx2 = incs[4]

    # initialization
    l1 = Float64[]
    ld1 = Float64[]
    l2 = Float64[]
    ld2 = Float64[]
    
    t = 0.

    #---------- RK4
    for n in 1:1:N
	# save data
        push!(l1,x1)
        push!(ld1,dx1)
        push!(l2,x2)
        push!(ld2,dx2)
	
	    # compute next step
	    t = t+dt
	    
	    k1_1 = dt*dx1
	    k1_d1 = dt*f1(t,x1,dx1,x2,dx2)
	    k1_2 = dt*dx2
	    k1_d2 = dt*f2(t,x1,dx1,x2,dx2)

	    k2_1 = dt*(dx1 + k1_d1/2.)
	    k2_d1 = dt*f1(t, x1+k1_1/2., dx1+k1_d1/2., x2+k1_2/2., dx2+k1_d2/2.)
	    k2_2 = dt*(dx2 + k1_d2/2.)
	    k2_d2 = dt*f2(t, x1+k1_1/2., dx1+k1_d1/2., x2+k1_2/2., dx2+k1_d2/2.)

	    k3_1 = dt*(dx1 + k2_d1/2.)
	    k3_d1 = dt*f1(t, x1+k2_1/2., dx1+k2_d1/2., x2+k2_2/2., dx2+k2_d2/2.)
	    k3_2 = dt*(dx2 + k2_d2/2.)
	    k3_d2 = dt*f2(t, x1+k2_1/2., dx1+k2_d1/2., x2+k2_2/2., dx2+k2_d2/2.)

	    k4_1 = dt*(dx1 + k3_d1)
	    k4_d1 = dt*f1(t, x1+k3_1/2., dx1+k3_d1/2., x2+k3_2/2., dx2+k3_d2/2.)
	    k4_2 = dt*(dx2 + k3_d2/2)
	    k4_d2 = dt*f2(t, x1+k3_1/2., dx1+k3_d1/2., x2+k3_2/2., dx2+k3_d2/2.)		

	    x1n = x1 + k1_1/6. + k2_1/3. + k3_1/3. + k4_1/6.
	    dx1n = dx1 + k1_d1/6. + k2_d1/3. + k3_d1/3. + k4_d1/6.
	    x2n = x2 + k1_2/6. + k2_2/3. + k3_2/3. + k4_2/6.
	    dx2n = dx2 + k1_d2/6. + k2_d2/3. + k3_d2/3. + k4_d2/6.

	    # update variables
	    x1 = x1n
	    dx1 = dx1n
	    x2 = x2n
	    dx2 = dx2n
    
        println("done: t = $(round(t,digits=6))")
    end

    #----------- data saving

    path = out*"kak_moduli_v=$(dx1).jld2"
    @save path l1 ld1 l2 ld2
    println("data saved at "*path)

end

### moduli equations of motion

using ForwardDiff

function m2_step(model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0::Vector{Float64}, dM0::Vector{Float64})
    
    # params
    dx = x[2]-x[1]

    # coefficient functions
    e = zeros(Float64, length(M0),length(x))
    H = zeros(Float64, length(M0),length(M0),length(x))
    dW = zeros(Float64, length(M0),length(x))

    @threads for idx in 1:length(x)
        e[:,idx] .= ForwardDiff.gradient(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
        
        H[:,:,idx] .= ForwardDiff.hessian(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
        
        dW[:,idx] .= ForwardDiff.gradient(M -> W_kak(model,moduli,x[idx],M,gamma), M0)
    end

    #--- numerical integrals
    ddot = zeros(Float64, length(M0))

    # terms
    ee_11 = sum(e[1,:] .* e[1,:])*dx
    ee_12 = sum(e[1,:] .* e[2,:])*dx
    ee_21 = sum(e[2,:] .* e[1,:])*dx
    ee_22 = sum(e[2,:] .* e[2,:])*dx

    He_1 = sum(e[1,:] .* (H[1,1,:]*dM0[1]*dM0[1] + H[1,2,:]*dM0[1]*dM0[2] + H[2,1,:]*dM0[2]*dM0[1] + H[2,2,:]*dM0[2]*dM0[2]) )*dx
    He_2 = sum(e[2,:] .* (H[1,1,:]*dM0[1]*dM0[1] + H[1,2,:]*dM0[1]*dM0[2] + H[2,1,:]*dM0[2]*dM0[1] + H[2,2,:]*dM0[2]*dM0[2]) )*dx

    pW_1 = -sum(dW[1,:])*dx
    pW_2 = -sum(dW[2,:])*dx

    #	
 
    D = zeros(Float64, 2)
    G = zeros(Float64, 2,2)
    
    D[1] = pW_1 - He_1
    D[2] = pW_2 - He_2
    
    G[1,1] = ee_11; G[1,2] = ee_12
    G[2,1] = ee_21; G[2,2] = ee_22

    #== old method 
    D1 = pW_1 - He_1
    D2 = pW_2 - He_2
    
    M = ee_11*ee_22 - ee_21*ee_12

    # eqs
    ddot[1] = (D1 - D2*ee_21/ee_22)/(ee_11-(ee_21*ee_12)/ee_22)
    ddot[2] = D2*(1/ee_22 + ee_12*ee_21/ee_22/M) - D1*ee_12/M
    ==#

    if any(!isfinite, G) || rank(G) < size(G, 1)
	ddot = [0.,0.]
    else
	ddot = G \ D
    end    

    return ddot
end

function m3_step(model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0::Vector{Float64}, dM0::Vector{Float64})
    
    # params
    dx = x[2]-x[1]

    # coefficient functions
    e = zeros(Float64, 3,length(x))
    H = zeros(Float64, 3,3,length(x))
    dW = zeros(Float64, 3,length(x))

    @threads for idx in 1:length(x)
        e[:,idx] .= ForwardDiff.gradient(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
        
        H[:,:,idx] .= ForwardDiff.hessian(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
        
        dW[:,idx] .= ForwardDiff.gradient(M -> W_kak(model,moduli,x[idx],M,gamma), M0)
    end

    #--- numerical integrals
    ddot = zeros(Float64, 3)

    # terms
    ee_11 = sum(e[1,:] .* e[1,:])*dx
    ee_12 = sum(e[1,:] .* e[2,:])*dx
    ee_13 = sum(e[1,:] .* e[3,:])*dx
    ee_21 = sum(e[2,:] .* e[1,:])*dx
    ee_22 = sum(e[2,:] .* e[2,:])*dx
    ee_23 = sum(e[2,:] .* e[3,:])*dx
    ee_31 = sum(e[3,:] .* e[1,:])*dx
    ee_32 = sum(e[3,:] .* e[2,:])*dx
    ee_33 = sum(e[3,:] .* e[3,:])*dx

    He_1 = sum(e[1,:] .* (H[1,1,:]*dM0[1]*dM0[1] + H[1,2,:]*dM0[1]*dM0[2] + H[1,3,:]*dM0[1]*dM0[3] + H[2,1,:]*dM0[2]*dM0[1] + H[2,2,:]*dM0[2]*dM0[2] + H[2,3,:]*dM0[2]*dM0[3] + H[3,1,:]*dM0[3]*dM0[1] + H[3,2,:]*dM0[3]*dM0[2] + H[3,3,:]*dM0[3]*dM0[3]) )*dx
    He_2 = sum(e[2,:] .* (H[1,1,:]*dM0[1]*dM0[1] + H[1,2,:]*dM0[1]*dM0[2] + H[1,3,:]*dM0[1]*dM0[3] + H[2,1,:]*dM0[2]*dM0[1] + H[2,2,:]*dM0[2]*dM0[2] + H[2,3,:]*dM0[2]*dM0[3] + H[3,1,:]*dM0[3]*dM0[1] + H[3,2,:]*dM0[3]*dM0[2] + H[3,3,:]*dM0[3]*dM0[3]) )*dx
    He_3 = sum(e[3,:] .* (H[1,1,:]*dM0[1]*dM0[1] + H[1,2,:]*dM0[1]*dM0[2] + H[1,3,:]*dM0[1]*dM0[3] + H[2,1,:]*dM0[2]*dM0[1] + H[2,2,:]*dM0[2]*dM0[2] + H[2,3,:]*dM0[2]*dM0[3] + H[3,1,:]*dM0[3]*dM0[1] + H[3,2,:]*dM0[3]*dM0[2] + H[3,3,:]*dM0[3]*dM0[3]) )*dx

    pW_1 = -sum(dW[1,:])*dx
    pW_2 = -sum(dW[2,:])*dx
    pW_3 = -sum(dW[3,:])*dx

    ###
	
    D = zeros(Float64, 3)
    G = zeros(Float64, 3,3)
    
    D[1] = pW_1 - He_1
    D[2] = pW_2 - He_2
    D[3] = pW_3 - He_3
    
    G[1,1] = ee_11; G[1,2] = ee_12; G[1,3] = ee_13;
    G[2,1] = ee_21; G[2,2] = ee_22; G[2,3] = ee_23;
    G[3,1] = ee_31; G[3,2] = ee_32; G[3,3] = ee_33;

    #==
    if any(!isfinite, G) # fallback, not totally precise
	D1 = pW_1 - He_1
	D2 = pW_2 - He_2
	D3 = pW_3 - He_3

	M = ee_11*ee_22 - ee_21*ee_12

	# eqs
	ddot[3] = (D3/ee_33 - (ee_13*ee_22*D1)/(ee_33*M) + (ee_13*D2*ee_21)/(ee_33*M) - (ee_23*D2)/(ee_33*ee_22) + (ee_23*D1*ee_12)/(ee_33*M) - (ee_23*ee_12*ee_21*D2)/(ee_33*M*ee_22) )/( 1 + (ee_13*ee_21*ee_32)/(ee_33*M) - (ee_13*ee_22*ee_31)/(ee_33*M) + (ee_23*ee_12*ee_31)/(ee_33*M) - (ee_12*ee_21*ee_32*ee_23)/(M*ee_22*ee_33) - (ee_23*ee_32)/(ee_33*ee_22) )
	ddot[2] = D2/ee_22 - (D1*ee_12)/M + (ee_12*ee_21*D2)/(M*ee_22) + ( (ee_12*ee_31)/M - (ee_12*ee_21*ee_31)/(M*ee_22) - ee_32/ee_22 )*ddot[3]
	ddot[1] = ( (ee_11*ee_22)/M )*( D1/ee_11 - (ee_21*D2)/(ee_11*ee_22) + ( (ee_21*ee_32)/(ee_11*ee_22) - ee_31/ee_11 )*ddot[3] )
    
    else
	ddot = G \ D
    end   
    ==#

    if any(!isfinite, G) || rank(G) < size(G, 1)
    	ddot = [0.,0.,0.]
    else
    	ddot = G \ D
    end

    #-- debug
    #==
    println("pW_2 = ", pW_2, "  pW_3 = ", pW_3)
    println("He_2 = ", He_2, "  He_3 = ", He_3)
    println("cond(G) = ", cond(G))
    ==#
    #--
    
    return ddot
end

function m4_step(model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0::Vector{Float64}, dM0::Vector{Float64})
    
    # params
    dx = x[2]-x[1]

    # coefficient functions
    e = zeros(Float64, 4,length(x))
    H = zeros(Float64, 4,4,length(x))
    dW = zeros(Float64, 4,length(x))

    @threads for idx in 1:length(x)
        e[:,idx] .= ForwardDiff.gradient(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
        
        H[:,:,idx] .= ForwardDiff.hessian(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
        
        dW[:,idx] .= ForwardDiff.gradient(M -> W_kak(model,moduli,x[idx],M,gamma), M0)
    end

    #--- numerical integrals
    ddot = zeros(Float64, 4)
    D = zeros(Float64, 4)
    G = zeros(Float64, 4,4)
    
    # terms
	G = e * e' * dx

	H_dM = dropdims(sum(H .* (dM0 * dM0'), dims=(1,2)), dims=(1,2))
	He = vec(sum(e .* reshape(H_dM, 1, :), dims=2)) .* dx

	pW = -sum(dW, dims=2) .* dx
	pW = vec(pW)
	
    D = pW .- He

	###
    
    if any(!isfinite, G) || rank(G) < size(G, 1)
    	ddot = [0.,0.,0.,0.]
    else
    	ddot = G \ D
    end

    #-- debug
    #==
    println("pW_2 = ", pW_2, "  pW_3 = ", pW_3)
    println("He_2 = ", He_2, "  He_3 = ", He_3)
    println("cond(G) = ", cond(G))
    ==#
    #--
    
    return ddot
end



# 4th-order Runge-Kutta (numerical)

function moduli_RK4_nm2(type::String,model::String,moduli::String,incs::Array{Float64},space::Array{Float64},time::Array{Float64})
    # incs : Vector{Float64} : initial conditions : [m1_0, dm1_0, m2_0, dm2_0]

    # unpacking
    dt = time[2]
    N = time[1]/dt

    x1 = incs[1]
    dx1 = incs[2]
    x2 = incs[3]
    dx2 = incs[4]
    
    if moduli == "aB" || moduli == "pR"  # necessary for grid selection
        gamma = 0.
    elseif moduli == "maB" || moduli == "mpR"
        gamma = 1/sqrt(1-incs[2]^2)
    end

    # initialization
    l1 = Float64[]
    ld1 = Float64[]
    l2 = Float64[]
    ld2 = Float64[]

    if type == "interp"
        
        Ch_grid = open("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/Ch_model=$(model)_moduli=$(moduli).jls") do io; deserialize(io); end
        gpV_grid = open("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/gpV_model=$(model)_moduli=$(moduli).jls") do io; deserialize(io); end
        
        X1 = open("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/X1_model=$(model)_moduli=$(moduli).jls") do io; deserialize(io); end
        X2 = open("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/X2_model=$(model)_moduli=$(moduli).jls") do io; deserialize(io); end
        #=
        Ch_grid = npzread("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/Ch_model=$(model)_moduli=$(moduli)_gamma=$(gamma).npy")
        dV_grid = npzread("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/dV_model=$(model)_moduli=$(moduli)_gamma=$(gamma).npy")
        
        X1 = npzread("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/X1_model=$(model)_moduli=$(moduli).npy")
        X2 = npzread("/home/velni/phd/w/scc/1d/kak_moduli/data/grid/phi4/aB/X2_model=$(model)_moduli=$(moduli).npy")
        =#
    end
    
    t = 0.

    println()
    println("#--------------------------------------------------#")
    println()
    println("KAK collision: a0=$(x1), v0=$(dx1), B0=$(x2), dB0=$(dx2)")
    println()

    #---------- RK4
    @showprogress 1 "Computing..." for n in 1:1:N 
        @inbounds @fastmath begin
	    # save data
            push!(l1,x1)
            push!(ld1,dx1)
            push!(l2,x2)
            push!(ld2,dx2)
	
            # compute next step
            t = t+dt
            
            if type == "fr"
                ddot_step_1 = m2_step(model,moduli,gamma, space, [x1,x2], [dx1,dx2])
                k1_1 = dt*dx1
                k1_d1 = dt*ddot_step_1[1]
                k1_2 = dt*dx2
                k1_d2 = dt*ddot_step_1[2]

                ddot_step_2 = m2_step(model,moduli,gamma, space, [x1+k1_1/2., x2+k1_2/2.], [dx1+k1_d1/2., dx2+k1_d2/2.])
                k2_1 = dt*(dx1 + k1_d1/2.)
                k2_d1 = dt*ddot_step_2[1]
                k2_2 = dt*(dx2 + k1_d2/2.)
                k2_d2 = dt*ddot_step_2[2]

                ddot_step_3 = m2_step(model,moduli,gamma, space, [x1+k2_1/2., x2+k2_2/2.], [dx1+k2_d1/2., dx2+k2_d2/2.])
                k3_1 = dt*(dx1 + k2_d1/2.)
                k3_d1 = dt*ddot_step_3[1]
                k3_2 = dt*(dx2 + k2_d2/2.)
                k3_d2 = dt*ddot_step_3[2]

                ddot_step_4 = m2_step(model,moduli,gamma, space, [x1+k3_1, x2+k3_2], [dx1+k3_d1, dx2+k3_d2])
                k4_1 = dt*(dx1 + k3_d1)
                k4_d1 = dt*ddot_step_4[1]
                k4_2 = dt*(dx2 + k3_d2)
                k4_d2 = dt*ddot_step_4[2]

            elseif type == "interp"
                ddot_step_1 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1,x2], [dx1,dx2])
                k1_1 = dt*dx1
                k1_d1 = dt*ddot_step_1[1]
                k1_2 = dt*dx2
                k1_d2 = dt*ddot_step_1[2]

                ddot_step_2 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1+k1_1/2., x2+k1_2/2.], [dx1+k1_d1/2., dx2+k1_d2/2.])
                k2_1 = dt*(dx1 + k1_d1/2.)
                k2_d1 = dt*ddot_step_2[1]
                k2_2 = dt*(dx2 + k1_d2/2.)
                k2_d2 = dt*ddot_step_2[2]

                ddot_step_3 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1+k2_1/2., x2+k2_2/2.], [dx1+k2_d1/2., dx2+k2_d2/2.])
                k3_1 = dt*(dx1 + k2_d1/2.)
                k3_d1 = dt*ddot_step_3[1]
                k3_2 = dt*(dx2 + k2_d2/2.)
                k3_d2 = dt*ddot_step_3[2]

                ddot_step_4 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1+k3_1, x2+k3_2], [dx1+k3_d1, dx2+k3_d2])
                k4_1 = dt*(dx1 + k3_d1)
                k4_d1 = dt*ddot_step_4[1]
                k4_2 = dt*(dx2 + k3_d2)
                k4_d2 = dt*ddot_step_4[2]

            end

            x1n = x1 + k1_1/6. + k2_1/3. + k3_1/3. + k4_1/6.
            dx1n = dx1 + k1_d1/6. + k2_d1/3. + k3_d1/3. + k4_d1/6.
            x2n = x2 + k1_2/6. + k2_2/3. + k3_2/3. + k4_2/6.
            dx2n = dx2 + k1_d2/6. + k2_d2/3. + k3_d2/3. + k4_d2/6.

            # update variables
            x1 = x1n
            dx1 = dx1n
            x2 = x2n
            dx2 = dx2n
    
        end
    end

    return l1,ld1,l2,ld2
end

function moduli_RK4_nm3(type::String,model::String,moduli::String,incs::Array{Float64},space::Array{Float64},time::Array{Float64})
    # incs : Vector{Float64} : initial conditions : [m1_0,dm1_0, m2_0,dm2_0, m3_0,dm3_0]

    # unpacking
    dt 	= time[2]
    N 	= time[1]/dt

    x1 	= incs[1]
    dx1 = incs[2]
    x2 	= incs[3]
    dx2 = incs[4]
    x3	= incs[5]
    dx3 = incs[6]
       
    # initialization
    l1 	= Float64[]
    ld1 = Float64[]
    l2 	= Float64[]
    ld2 = Float64[]
    l3 	= Float64[] 
    ld3 = Float64[]

	### gamma sampling only
	vs = range(0.0, 0.5, length=50)
	gamma_vals = 1 ./ sqrt.(1 .- vs .^ 2) 
	#gamma = 2.294157338705618 # v=0.9
	#gamma = 7.088812050083354 # v=0.99
	###

    # gamma selection
    if moduli == "pR2"
        gamma = 0.
    elseif moduli == "mpR2" || moduli == "mmpR2"
        #gamma = 1/sqrt(1-incs[2]^2)
        gamma = gamma_vals[19] # do gamma_idx+1
	end

    # method selection
    if type == "interp"
	# nothing    
    end

    t = 0.

    println()
    println("#--------------------------------------------------#")
    println()
    println("KAK collision: M1=$(incs[1]), dM1=$(incs[2]), M2=$(incs[3]), dM2=$(incs[4]), M3=$(incs[5]), dM3=$(incs[6]), gamma=$(gamma)")
    println()

    #---------- RK4
    @showprogress 1 "Computing..." for n in 1:1:N 
        @inbounds @fastmath begin
	    	# save data
        	push!(l1,x1)
        	push!(ld1,dx1)
            push!(l2,x2)
            push!(ld2,dx2)
	    	push!(l3,x3)
	    	push!(ld3,dx3)
	
            # compute next step
            t = t+dt
            
            if type == "fr"
				ddot_step_1 = m3_step(model,moduli,gamma, space, [x1,x2,x3], [dx1,dx2,dx3])
                k1_1 		= dt*dx1
                k1_d1 		= dt*ddot_step_1[1]
                k1_2 		= dt*dx2
                k1_d2 		= dt*ddot_step_1[2]
				k1_3 		= dt*dx3
				k1_d3		= dt*ddot_step_1[3]

                ddot_step_2 = m3_step(model,moduli,gamma, space, [x1+k1_1/2., x2+k1_2/2., x3+k1_3/2], [dx1+k1_d1/2., dx2+k1_d2/2., dx3+k1_d3/2.])
                k2_1 		= dt*(dx1 + k1_d1/2.)
                k2_d1 		= dt*ddot_step_2[1]
                k2_2 		= dt*(dx2 + k1_d2/2.)
                k2_d2 		= dt*ddot_step_2[2]
				k2_3		= dt*(dx3 + k1_d3/2.)
				k2_d3		= dt*ddot_step_2[3]

                ddot_step_3 = m3_step(model,moduli,gamma, space, [x1+k2_1/2., x2+k2_2/2., x3+k2_3/2.], [dx1+k2_d1/2., dx2+k2_d2/2., dx3+k2_d3/2.])
                k3_1 		= dt*(dx1 + k2_d1/2.)
                k3_d1 		= dt*ddot_step_3[1]
                k3_2 		= dt*(dx2 + k2_d2/2.)
                k3_d2 		= dt*ddot_step_3[2]
				k3_3 		= dt*(dx3 + k2_d3/2.)
				k3_d3		= dt*ddot_step_3[3]

                ddot_step_4 = m3_step(model,moduli,gamma, space, [x1+k3_1, x2+k3_2, x3+k3_3], [dx1+k3_d1, dx2+k3_d2, dx3+k3_d3])
                k4_1 		= dt*(dx1 + k3_d1)
                k4_d1 		= dt*ddot_step_4[1]
                k4_2 		= dt*(dx2 + k3_d2)
                k4_d2 		= dt*ddot_step_4[2]
				k4_3		= dt*(dx3 + k3_d3)
				k4_d3		= dt*ddot_step_4[3]

            elseif type == "interp"
				# nothing	
	    	end

            x1n 	= x1 	+ k1_1/6. 	+ k2_1/3. 	+ k3_1/3. 	+ k4_1/6. 
            dx1n	= dx1 	+ k1_d1/6. 	+ k2_d1/3. 	+ k3_d1/3. 	+ k4_d1/6. 
            x2n 	= x2 	+ k1_2/6. 	+ k2_2/3. 	+ k3_2/3. 	+ k4_2/6. 
            dx2n 	= dx2 	+ k1_d2/6. 	+ k2_d2/3. 	+ k3_d2/3. 	+ k4_d2/6. 
            x3n 	= x3 	+ k1_3/6. 	+ k2_3/3. 	+ k3_3/3. 	+ k4_3/6. 
            dx3n 	= dx3 	+ k1_d3/6. 	+ k2_d3/3. 	+ k3_d3/3. 	+ k4_d3/6. 

            # update variables
            x1 	= x1n
            dx1 = dx1n
            x2 	= x2n
            dx2 = dx2n
	    	x3 	= x3n
	    	dx3 = dx3n
        end
    end

    return l1,ld1,l2,ld2,l3,ld3
end

function moduli_RK4_nm4(type::String,model::String,moduli::String,incs::Array{Float64},space::Array{Float64},time::Array{Float64})
    # incs : Vector{Float64} : initial conditions : [m1_0,dm1_0, m2_0,dm2_0, m3_0,dm3_0, m4_0,dm4_0]

    # unpacking
    dt 	= time[2]
    N 	= time[1]/dt

    x1 	= incs[1]
    dx1 = incs[2]
    x2 	= incs[3]
    dx2 = incs[4]
    x3	= incs[5]
    dx3 = incs[6]
	x4 	= incs[7]
	dx4 = incs[8]
       
    # initialization
    l1 	= Float64[]
    ld1 = Float64[]
    l2 	= Float64[]
    ld2 = Float64[]
    l3 	= Float64[] 
    ld3 = Float64[]
	l4 	= Float64[]
	ld4 = Float64[]

	### gamma sampling only
	#vs = range(0.0, 0.5, length=50)
	#gamma_vals = 1 ./ sqrt.(1 .- vs .^ 2) 
	#gamma = 2.294157338705618 # v=0.9
	#gamma = 7.088812050083354 # v=0.99
	###

    # gamma selection
    if moduli == "bpR2"
        gamma = 0.
    elseif moduli == "mbpR2"
        gamma = 1/sqrt(1-incs[2]^2)
        #gamma = gamma_vals[19] # do gamma_idx+1
	end

    t = 0.

    println()
    println("#--------------------------------------------------#")
    println()
    println("KAK collision: M1=$(incs[1]), dM1=$(incs[2]), M2=$(incs[3]), dM2=$(incs[4]), M3=$(incs[5]), dM3=$(incs[6]), M4=$(incs[7]), dM4=$(incs[8]), gamma=$(gamma)")
    println()

    #---------- RK4
    @showprogress 1 "Computing..." for n in 1:1:N 
        @inbounds @fastmath begin
	    	# save data
        	push!(l1,x1)
        	push!(ld1,dx1)
            push!(l2,x2)
            push!(ld2,dx2)
	    	push!(l3,x3)
	    	push!(ld3,dx3)
			push!(l4,x4)
			push!(ld4,dx4)
	
            # compute next step
            t = t+dt
            
            if type == "fr"
				ddot_step_1 = m4_step(model,moduli,gamma, space, [x1,x2,x3,x4], [dx1,dx2,dx3,dx4])
                k1_1 		= dt*dx1
                k1_d1 		= dt*ddot_step_1[1]
                k1_2 		= dt*dx2
                k1_d2 		= dt*ddot_step_1[2]
				k1_3 		= dt*dx3
				k1_d3		= dt*ddot_step_1[3]
				k1_4		= dt*dx4
				k1_d4		= dt*ddot_step_1[4]

                ddot_step_2 = m4_step(model,moduli,gamma, space, [x1+k1_1/2., x2+k1_2/2., x3+k1_3/2., x4+k1_4/2.], [dx1+k1_d1/2., dx2+k1_d2/2., dx3+k1_d3/2., dx4+k1_d4/2.])
                k2_1 		= dt*(dx1 + k1_d1/2.)
                k2_d1 		= dt*ddot_step_2[1]
                k2_2 		= dt*(dx2 + k1_d2/2.)
                k2_d2 		= dt*ddot_step_2[2]
				k2_3		= dt*(dx3 + k1_d3/2.)
				k2_d3		= dt*ddot_step_2[3]
				k2_4		= dt*(dx4 + k1_d4/2.)
				k2_d4		= dt*ddot_step_2[4]

                ddot_step_3 = m4_step(model,moduli,gamma, space, [x1+k2_1/2., x2+k2_2/2., x3+k2_3/2., x4+k2_4/2.], [dx1+k2_d1/2., dx2+k2_d2/2., dx3+k2_d3/2., dx4+k2_d4/2.])
                k3_1 		= dt*(dx1 + k2_d1/2.)
                k3_d1 		= dt*ddot_step_3[1]
                k3_2 		= dt*(dx2 + k2_d2/2.)
                k3_d2 		= dt*ddot_step_3[2]
				k3_3 		= dt*(dx3 + k2_d3/2.)
				k3_d3		= dt*ddot_step_3[3]
				k3_4		= dt*(dx4 + k2_d4/2.)
				k3_d4		= dt*ddot_step_3[4]

                ddot_step_4 = m4_step(model,moduli,gamma, space, [x1+k3_1, x2+k3_2, x3+k3_3, x4+k3_4], [dx1+k3_d1, dx2+k3_d2, dx3+k3_d3, dx4+k3_d4])
                k4_1 		= dt*(dx1 + k3_d1)
                k4_d1 		= dt*ddot_step_4[1]
                k4_2 		= dt*(dx2 + k3_d2)
                k4_d2 		= dt*ddot_step_4[2]
				k4_3		= dt*(dx3 + k3_d3)
				k4_d3		= dt*ddot_step_4[3]
				k4_4		= dt*(dx4 + k3_d4)
				k4_d4		= dt*ddot_step_4[4]

            elseif type == "interp"
				# nothing	
	    	end

            x1n 	= x1 	+ k1_1/6. 	+ k2_1/3. 	+ k3_1/3. 	+ k4_1/6. 
            dx1n	= dx1 	+ k1_d1/6. 	+ k2_d1/3. 	+ k3_d1/3. 	+ k4_d1/6. 
            x2n 	= x2 	+ k1_2/6. 	+ k2_2/3. 	+ k3_2/3. 	+ k4_2/6. 
            dx2n 	= dx2 	+ k1_d2/6. 	+ k2_d2/3. 	+ k3_d2/3. 	+ k4_d2/6. 
            x3n 	= x3 	+ k1_3/6. 	+ k2_3/3. 	+ k3_3/3. 	+ k4_3/6. 
            dx3n 	= dx3 	+ k1_d3/6. 	+ k2_d3/3. 	+ k3_d3/3. 	+ k4_d3/6. 
	        x4n 	= x4 	+ k1_4/6. 	+ k2_4/3. 	+ k3_4/3. 	+ k4_4/6. 
            dx4n 	= dx4 	+ k1_d4/6. 	+ k2_d4/3. 	+ k3_d4/3. 	+ k4_d4/6. 
	
            # update variables
            x1 	= x1n
            dx1 = dx1n
            x2 	= x2n
            dx2 = dx2n
	    	x3 	= x3n
	    	dx3 = dx3n
			x4  = x4n
			dx4 = dx4n 
        end
    end

    return l1,ld1,l2,ld2,l3,ld3,l4,ld4
end


### moduli grid interpolation

function mkgrid_m2(model::String,moduli::String,gamma::Float64,X1::Array{Float64},X2::Array{Float64},x::Array{Float64},out::String,output_format::String)

    # params
    dx = x[2]-x[1]

    l1 = length(X1)
    l2 = length(X2)
    lx = length(x)

    # coefficient grids
    ChS = zeros(Float64, 2,2,2,l1,l2) # (nº of indices, nº of moduli)
    gpV = zeros(Float64, 2,l1,l2)
    g = zeros(Float64, 2,2,l1,l2)
    gc = zeros(Float64, 2,2,l1,l2)

    e = zeros(Float64, 2,lx)
    H = zeros(Float64, 2,2,lx)
    dW = zeros(Float64, 2,lx)

    println()
    println("#--------------------------------------------------#")
    println()
    println("e.o.m. coefficients grid")
    println()
   
    M0 = zeros(Float64, 2)

    @showprogress 1 "Computing grid..." for idx1 in 1:l1
        @inbounds @fastmath for idx2 in 1:l2, idx in 1:lx
            M0[1] = X1[idx1]; M0[2] = X2[idx2]

            e[:,idx] .= ForwardDiff.gradient(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
            H[:,:,idx] .= ForwardDiff.hessian(M -> F_kak(model,moduli,x[idx],M,gamma), M0)
            dW[:,idx] .= ForwardDiff.gradient(M -> W_kak(model,moduli,x[idx],M,gamma), M0)
    
            #--- numerical integrals
    
            g_11 = sum(e[1,:] .* e[1,:])*dx
            g_12 = sum(e[1,:] .* e[2,:])*dx
            g_21 = sum(e[2,:] .* e[1,:])*dx
            g_22 = sum(e[2,:] .* e[2,:])*dx

            # contravariant metric
            det_g = g_11*g_22-g_12*g_21
            gc_11 = g_22/det_g
            gc_12 = -g_21/det_g
            gc_21 = -g_12/det_g
            gc_22 = g_11/det_g

            # Levi-Civita connection
            C_1_11 = gc_11*sum(e[1,:].*H[1,1,:])*dx + gc_12*sum(e[2,:].*H[1,1,:])*dx
            C_1_12 = gc_11*sum(e[1,:].*H[1,2,:])*dx + gc_12*sum(e[2,:].*H[1,2,:])*dx
            C_1_21 = gc_11*sum(e[1,:].*H[2,1,:])*dx + gc_12*sum(e[2,:].*H[2,1,:])*dx
            C_1_22 = gc_11*sum(e[1,:].*H[2,2,:])*dx + gc_12*sum(e[2,:].*H[2,2,:])*dx

            C_2_11 = gc_21*sum(e[1,:].*H[1,1,:])*dx + gc_22*sum(e[2,:].*H[1,1,:])*dx
            C_2_12 = gc_21*sum(e[1,:].*H[1,2,:])*dx + gc_22*sum(e[2,:].*H[1,2,:])*dx
            C_2_21 = gc_21*sum(e[1,:].*H[2,1,:])*dx + gc_22*sum(e[2,:].*H[2,1,:])*dx
            C_2_22 = gc_21*sum(e[1,:].*H[2,2,:])*dx + gc_22*sum(e[2,:].*H[2,2,:])*dx 

            # contravariant derivative of potential
            dV_1 = sum(dW[1,:])*dx
            dV_2 = sum(dW[2,:])*dx

            dcV_1 = gc_11*dV_1 + gc_12*dV_2
            dcV_2 = gc_21*dV_1 + gc_22*dV_2

            # return 
            ChS[1,1,1,idx1,idx2] = C_1_11
            ChS[1,1,2,idx1,idx2] = C_1_12
            ChS[1,2,1,idx1,idx2] = C_1_21
            ChS[1,2,2,idx1,idx2] = C_1_22

            ChS[2,1,1,idx1,idx2] = C_2_11
            ChS[2,1,2,idx1,idx2] = C_2_12
            ChS[2,2,1,idx1,idx2] = C_2_21
            ChS[2,2,2,idx1,idx2] = C_2_22

            gpV[1,idx1,idx2] = dcV_1
            gpV[2,idx1,idx2] = dcV_2

            g[1,1,idx1,idx2] = g_11
            g[1,2,idx1,idx2] = g_12
            g[2,1,idx1,idx2] = g_21
            g[2,2,idx1,idx2] = g_22

            gc[1,1,idx1,idx2] = gc_11
            gc[1,2,idx1,idx2] = gc_12
            gc[2,1,idx1,idx2] = gc_21
            gc[2,2,idx1,idx2] = gc_22

        end
    end
   
    #---------- point interpolation at X_1 = 0

    bad = findall(isnan, g[1,1,:,1])

    @showprogress 1 "Fixing nan values..." for bad_idx in bad
        xs = [X1[bad_idx-2],X1[bad_idx-1],X1[bad_idx+1]]

        @inbounds @fastmath for idx2 in 1:l2    
            ys_ChS_1_11 = [ChS[1,1,1,bad_idx-2,idx2],ChS[1,1,1,bad_idx-1,idx2],ChS[1,1,1,bad_idx+1,idx2]]
            ys_ChS_1_12 = [ChS[1,1,2,bad_idx-2,idx2],ChS[1,1,2,bad_idx-1,idx2],ChS[1,1,2,bad_idx+1,idx2]]
            ys_ChS_1_21 = [ChS[1,2,1,bad_idx-2,idx2],ChS[1,2,1,bad_idx-1,idx2],ChS[1,2,1,bad_idx+1,idx2]]
            ys_ChS_1_22 = [ChS[1,2,2,bad_idx-2,idx2],ChS[1,2,2,bad_idx-1,idx2],ChS[1,2,2,bad_idx+1,idx2]]
            ys_ChS_2_11 = [ChS[2,1,1,bad_idx-2,idx2],ChS[2,1,1,bad_idx-1,idx2],ChS[2,1,1,bad_idx+1,idx2]]
            ys_ChS_2_12 = [ChS[2,1,2,bad_idx-2,idx2],ChS[2,1,2,bad_idx-1,idx2],ChS[2,1,2,bad_idx+1,idx2]]
            ys_ChS_2_21 = [ChS[2,2,1,bad_idx-2,idx2],ChS[2,2,1,bad_idx-1,idx2],ChS[2,2,1,bad_idx+1,idx2]]
            ys_ChS_2_22 = [ChS[2,2,2,bad_idx-2,idx2],ChS[2,2,2,bad_idx-1,idx2],ChS[2,2,2,bad_idx+1,idx2]]
            
            ys_gpV_1 = [gpV[1,bad_idx-2,idx2],gpV[1,bad_idx-1,idx2],gpV[1,bad_idx+1,idx2]]
            ys_gpV_2 = [gpV[2,bad_idx-2,idx2],gpV[2,bad_idx-1,idx2],gpV[2,bad_idx+1,idx2]]

            ChS[1,1,1,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_1_11)
            ChS[1,1,2,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_1_12)
            ChS[1,2,1,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_1_21)
            ChS[1,2,2,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_1_22)
            ChS[2,1,1,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_2_11)
            ChS[2,1,2,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_2_12)
            ChS[2,2,1,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_2_21)
            ChS[2,2,2,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_ChS_2_22)

            gpV[1,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_gpV_1)
            gpV[2,bad_idx,idx2] = lip(2,X1[bad_idx],xs,ys_gpV_2)
        end
    end

    #----------- data saving
    
    if output_format == "jls"
        path_c = out*"/Ch_model=$(model)_moduli=$(moduli)_gamma=$(gamma).jls"
        path_v = out*"/dV_model=$(model)_moduli=$(moduli)_gamma=$(gamma).jls"
        path_g = out*"/g_model=$(model)_moduli=$(moduli)_gamma=$(gamma).jls"
        path_gc = out*"/gc_model=$(model)_moduli=$(moduli)_gamma=$(gamma).jls"

        open(path_c, "w") do io; serialize(io, ChS); end
        open(path_v, "w") do io; serialize(io, gpV); end
        open(path_g, "w") do io; serialize(io, g); end
        open(path_gc, "w") do io; serialize(io, gc); end
        
    elseif output_format == "npy"
        npzwrite(out*"/Ch_model=$(model)_moduli=$(moduli)_gamma=$(gamma).npy", ChS)
        npzwrite(out*"/dV_model=$(model)_moduli=$(moduli)_gamma=$(gamma).npy", gpV)
        npzwrite(out*"/g_model=$(model)_moduli=$(moduli)_gamma=$(gamma).npy", g)
        npzwrite(out*"/gc_model=$(model)_moduli=$(moduli)_gamma=$(gamma).npy", gc)

    end

    println()
    println("Data saved at "*out )
    println()
    println("#--------------------------------------------------#")
    println()

end

function m2_step_interp(Ch_grid::Array{Float64},dV_grid::Array{Float64},X1::Array{Float64},X2::Array{Float64},M0::Array{Float64}, dM0::Array{Float64})
    
    #--- interpolation
    l1 = length(X1)
    l2 = length(X2)

    Ch_itp = zeros(Float64, 2,2,2)
    dV_itp = zeros(Float64, 2)

    #----- bilinear interpolation # BAD
    #= 
    # find indices of cell that contains M0
    idx1 = searchsortedlast(X1,M0[1])
    idx2 = searchsortedlast(X2,M0[2]) 

    # clamp values
    idx1 = clamp(idx1,1,l1-1)
    idx2 = clamp(idx2,1,l2-1)

    # cell corners
    X1_B = X1[idx1]; X1_T = X1[idx1+1]
    X2_B = X2[idx2]; X2_T = X2[idx2+1]
    t = (M0[1] - X1_B)/(X1_T - X1_B)
    u = (M0[2] - X2_B)/(X2_T - X2_B)
    
    @tturbo for k in 1:2, j in 1:2, i in 1:2
        # cell corner values
        Q11 = Ch_grid[i,j,k,idx1,idx2]
        Q12 = Ch_grid[i,j,k,idx1,idx2+1]
        Q21 = Ch_grid[i,j,k,idx1+1,idx2]
        Q22 = Ch_grid[i,j,k,idx1+1,idx2+1]

        # bilinear interpolation        
        Ch_itp[i,j,k] = (1-t)*(1-u)*Q11 + (1-t)*u*Q12 + t*(1-u)*Q21 + t*u*Q22
    end

    @tturbo for i in 1:2
        # cell corner values (dV)
        Q11 = dV_grid[i,idx1,idx2]
        Q12 = dV_grid[i,idx1,idx2+1]
        Q21 = dV_grid[i,idx1+1,idx2]
        Q22 = dV_grid[i,idx1+1,idx2+1]

        dV_itp[i] = (1-t)*(1-u)*Q11 + (1-t)*u*Q12 + t*(1-u)*Q21 + t*u*Q22
    
    end
    =#
    #----- quadratic interpolation # ALMOST GOOD
    #=
    M1 = M0[1]; M2= M0[2]

    idx1 = searchsortedlast(X1, M1)
    idx2 = searchsortedlast(X2, M2)

    idx1 = clamp.(idx1-1:idx1+1, 1,l1)
    idx2 = clamp.(idx2-1:idx2+1, 1,l2)

    g = zeros(Float64, 3)

    @inbounds @fastmath for i in 1:2
        dV = dV_grid[i,:,:]

        @tturbo for l in 1:3
            L0 = ((M1-X1[idx1[2]])*(M1-X1[idx1[3]]))/((X1[idx1[1]]-X1[idx1[2]])*(X1[idx1[1]]-X1[idx1[3]]))
            L1 = ((M1-X1[idx1[1]])*(M1-X1[idx1[3]]))/((X1[idx1[2]]-X1[idx1[1]])*(X1[idx1[2]]-X1[idx1[3]]))
            L2 = ((M1-X1[idx1[1]])*(M1-X1[idx1[2]]))/((X1[idx1[3]]-X1[idx1[1]])*(X1[idx1[3]]-X1[idx1[2]]))

            # interpolation along X1
            g[l] = dV[idx1[1],idx2[l]]*L0 + dV[idx1[2],idx2[l]]*L1 + dV[idx1[3],idx2[l]]*L2
        end

        # interpolation along X2 
        L0 = ((M2-X2[idx2[2]])*(M2-X2[idx2[3]]))/((X2[idx2[1]]-X2[idx2[2]])*(X2[idx2[1]]-X2[idx2[3]]))
        L1 = ((M2-X2[idx2[1]])*(M2-X2[idx2[3]]))/((X2[idx2[2]]-X2[idx2[1]])*(X2[idx2[2]]-X2[idx2[3]]))
        L2 = ((M2-X2[idx2[1]])*(M2-X2[idx2[2]]))/((X2[idx2[3]]-X2[idx2[1]])*(X2[idx2[3]]-X2[idx2[2]]))

        #
        
        dV_itp[i] = g[1]*L0 + g[2]*L1 + g[3]*L2

        @inbounds @fastmath for k in 1:2, j in 1:2
            Ch = Ch_grid[i,j,k,:,:]

            @tturbo for l in 1:3
                L0 = ((M1-X1[idx1[2]])*(M1-X1[idx1[3]]))/((X1[idx1[1]]-X1[idx1[2]])*(X1[idx1[1]]-X1[idx1[3]]))
                L1 = ((M1-X1[idx1[1]])*(M1-X1[idx1[3]]))/((X1[idx1[2]]-X1[idx1[1]])*(X1[idx1[2]]-X1[idx1[3]]))
                L2 = ((M1-X1[idx1[1]])*(M1-X1[idx1[2]]))/((X1[idx1[3]]-X1[idx1[1]])*(X1[idx1[3]]-X1[idx1[2]]))

                # interpolation along X1
                g[l] = Ch[idx1[1],idx2[l]]*L0 + Ch[idx1[2],idx2[l]]*L1 + Ch[idx1[3],idx2[l]]*L2
            end

            # interpolation along X2
            L0 = ((M2-X2[idx2[2]])*(M2-X2[idx2[3]]))/((X2[idx2[1]]-X2[idx2[2]])*(X2[idx2[1]]-X2[idx2[3]]))
            L1 = ((M2-X2[idx2[1]])*(M2-X2[idx2[3]]))/((X2[idx2[2]]-X2[idx2[1]])*(X2[idx2[2]]-X2[idx2[3]]))
            L2 = ((M2-X2[idx2[1]])*(M2-X2[idx2[2]]))/((X2[idx2[3]]-X2[idx2[1]])*(X2[idx2[3]]-X2[idx2[2]]))

            #
        
            Ch_itp[i,j,k] = g[1]*L0 + g[2]*L1 + g[3]*L2
    
        end
    end
    =#
    #----- spline interpolation (Interpolations.jl)

    X1_r = LinRange(X1[1], X1[end], length(X1))
    X2_r = LinRange(X2[1], X2[end], length(X2))

    @inbounds for k in 1:2
        M1 = M0[1]; M2 = M0[2]       
        
        Y_dV = dV_grid[k,:,:]
        p_itp_dV = interpolate(Y_dV, BSpline(Quadratic(Line())), OnGrid())
        itp_dV = extrapolate(scale(p_itp_dV, X1_r, X2_r),Line())
        dV_itp[k] = itp_dV[M1,M2]

        @inbounds for j in 1:2, i in 1:2
            Y_Ch = Ch_grid[i,j,k,:,:]
            p_itp_Ch = interpolate(Y_Ch, BSpline(Quadratic(Line())), OnGrid())
            itp_Ch = extrapolate(scale(p_itp_Ch, X1_r, X2_r),Line())
            Ch_itp[i,j,k] = itp_Ch[M1,M2]
        end
    end

    #----- coefficients

    i1 = -( Ch_itp[1,1,1]*dM0[1]*dM0[1] + Ch_itp[1,1,2]*dM0[1]*dM0[2] + Ch_itp[1,2,1]*dM0[2]*dM0[1] + Ch_itp[1,2,2]*dM0[2]*dM0[2] ) - dV_itp[1]
    i2 = -( Ch_itp[2,1,1]*dM0[1]*dM0[1] + Ch_itp[2,1,2]*dM0[1]*dM0[2] + Ch_itp[2,2,1]*dM0[2]*dM0[1] + Ch_itp[2,2,2]*dM0[2]*dM0[2] ) - dV_itp[2]

    return [i1,i2]
end

function FAST_moduli_RK4_nm2(Ch_grid::Array{Float64},dV_grid::Array{Float64},X1::Array{Float64},X2::Array{Float64},model::String,moduli::String,incs::Array{Float64},space::Array{Float64},time::Array{Float64},out::String,output_format::String)
    # incs : Vector{Float64} : initial conditions : [m1_0, dm1_0, m2_0, dm2_0]
    # out : PATH : path to output folder

    if (output_format != "jld2") && (output_format != "npy")
        println("invalid output data type")
        return
    end

    # unpacking
    N = time[1]
    dt = time[2]

    x1 = incs[1]
    dx1 = incs[2]
    x2 = incs[3]
    dx2 = incs[4]
    
    # initialization
    l1 = Float64[]
    ld1 = Float64[]
    l2 = Float64[]
    ld2 = Float64[]

    t = 0.

    #---------- RK4

    println()
    @showprogress 1 "Computing KAK collision -- v0=$(dx1)" for n in 1:1:N  
        @inbounds @fastmath begin
            # save data
            push!(l1,x1)
            push!(ld1,dx1)
            push!(l2,x2)
            push!(ld2,dx2)

            # compute next step
            t = t+dt
                
            ddot_step_1 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1,x2], [dx1,dx2])
            k1_1 = dt*dx1
            k1_d1 = dt*ddot_step_1[1]
            k1_2 = dt*dx2
            k1_d2 = dt*ddot_step_1[2]

            ddot_step_2 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1+k1_1/2., x2+k1_2/2.], [dx1+k1_d1/2., dx2+k1_d2/2.])
            k2_1 = dt*(dx1 + k1_d1/2.)
            k2_d1 = dt*ddot_step_2[1]
            k2_2 = dt*(dx2 + k1_d2/2.)
            k2_d2 = dt*ddot_step_2[2]

            ddot_step_3 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1+k2_1/2., x2+k2_2/2.], [dx1+k2_d1/2., dx2+k2_d2/2.])
            k3_1 = dt*(dx1 + k2_d1/2.)
            k3_d1 = dt*ddot_step_3[1]
            k3_2 = dt*(dx2 + k2_d2/2.)
            k3_d2 = dt*ddot_step_3[2]

            ddot_step_4 = m2_step_interp(Ch_grid,dV_grid,X1,X2, [x1+k3_1/2., x2+k3_2/2.], [dx1+k3_d1/2., dx2+k3_d2/2.])
            k4_1 = dt*(dx1 + k3_d1)
            k4_d1 = dt*ddot_step_4[1]
            k4_2 = dt*(dx2 + k3_d2/2)
            k4_d2 = dt*ddot_step_4[2]

            # compute new variables
                
            x1n = x1 + k1_1/6. + k2_1/3. + k3_1/3. + k4_1/6.
            dx1n = dx1 + k1_d1/6. + k2_d1/3. + k3_d1/3. + k4_d1/6.
            x2n = x2 + k1_2/6. + k2_2/3. + k3_2/3. + k4_2/6.
            dx2n = dx2 + k1_d2/6. + k2_d2/3. + k3_d2/3. + k4_d2/6.

            # update variables
            x1 = x1n
            dx1 = dx1n
            x2 = x2n
            dx2 = dx2n
        end
    end
    println()

    #----------- data saving
    
    if output_format == "jld2"
        path = out*"/kak_moduli_v=$(ld1[1])_dt=$(dt).jld2"
        @save path l1 ld1 l2 ld2
  
    elseif output_format == "npy"
        npzwrite(out*"/a_v=$(ld1[1])_dt=$(dt).npy", l1)
        npzwrite(out*"/da_v=$(ld1[1])_dt=$(dt).npy", ld1)
        npzwrite(out*"/b_v=$(ld1[1])_dt=$(dt).npy", l2)
        npzwrite(out*"/db_v=$(ld1[1])_dt=$(dt).npy", ld2)
    end

    return l1,ld1,l2,ld2
end

#-------------------- Numerical initial conditions

function ode_num(s::Float64,model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0)
 
    # compute partials of g_aa
    # compute partials of V

    # params
    dx = x[2]-x[1]
    T = eltype(M0)

    # coefficient functions
    e = zeros(T, length(M0),length(x))
    v = zeros(T, length(x))

    @threads for idx in 1:length(x)
		e[:,idx] .= ForwardDiff.gradient(M -> F_kink(model,moduli,x[idx],M,gamma), M0)
    	
		v1 = ForwardDiff.derivative(x0 -> F_kink(model,moduli,x0,M0,gamma), x[idx])
		v2 = U_kink(model,moduli,x[idx],M0,gamma)
		v[idx] = 0.5*v1^2 + v2
    end

    # metric
    g_aa = sum(e[1,:] .* e[1,:])*dx
	
    # potential
	
    V = sum(v)*dx

    # ODE
    res = V - 0.5*s*g_aa

    return res
end

#

function broyden_1d(s::Float64,model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0::Vector{Float64})

	M1 = [M0[2]]
	a0 = M0[1]

	# main loop
	h = 0.001
	prec = 1e-5
	max_nit = 10

	W(varM0) = ode_num(s,model,moduli,gamma,x,varM0)

	epsilon = 1
	nit = 0
	while epsilon > prec && nit < max_nit
		# update counter
		nit = nit + 1

		# update moduli
		Mtemp = [a0,M1[end]]

		# compute residual
		F0 = (W(Mtemp .+ [0.,h]) - W(Mtemp .+ [0.,-h]))/(2*h)
		Fp = (W(Mtemp .+ [0.,h]) - 2*W(Mtemp) + W(Mtemp .+ [0.,-h]))/(h^2)

		# update step
		epsilon = abs(Fp)

		new_m1 = Mtemp[2] - F0/Fp

		# save data
		println("Step $(nit): m1 = $(new_m1)")

		push!(M1,new_m1)
	end

	return M1
 
end


function broyden_2d(s::Float64,model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0::Vector{Float64})

    M1 = [M0[2]]
    M2 = [M0[3]]
    a0 = M0[1]

    J = Matrix(I, 2,2)

    # main loop
    h = 0.0001
    prec = 1e-8
    max_nit = 35

    W(varM0) = ode_num(s,model,moduli,gamma,x,varM0)

    epsilon = 1
    nit = 0
    while epsilon > prec && nit < max_nit
    	nit = nit + 1		

		# update moduli
		Mtemp = [a0,M1[end], M2[end]]

		# compute residual
		Ftemp = ForwardDiff.gradient(M -> W(M), Mtemp)
					
		# update
		delta_m = -J \ Ftemp[2:3]

		new_m1 = Mtemp[2] + delta_m[1]
		new_m2 = Mtemp[3] + delta_m[2]

		Y = ForwardDiff.gradient(M -> W(M), [a0,new_m1,new_m2])[2:3] .- Ftemp[2:3]
		J += ((Y - J*delta_m) * delta_m')/(delta_m' * delta_m)

		# check termination
		Fnew = ForwardDiff.gradient(M -> W(M), [a0,new_m1,new_m2])
		epsilon = norm(Fnew[2:3])

		# save data
		println("gamma = $(gamma)")
		println("Step $(nit): (m1,m2) = ($(new_m1),$(new_m2))")

		push!(M1,new_m1); push!(M2,new_m2)
    end

    println("Iterations = $(nit)/$(max_nit)")

    return M1[end],M2[end]
 
end

function broyden_3d(s::Float64,model::String,moduli::String,gamma::Float64,x::Vector{Float64}, M0::Vector{Float64})

    M1 = [M0[2]]
    M2 = [M0[3]]
	M3 = [M0[4]]
    a0 = M0[1]

    J = Matrix(I, 3,3)

    # main loop
    h = 0.0001
    prec = 1e-8
    max_nit = 35

    W(varM0) = ode_num(s,model,moduli,gamma,x,varM0)

    epsilon = 1
    nit = 0
    while epsilon > prec && nit < max_nit
    	nit = nit + 1		

		# update moduli
		Mtemp = [a0,M1[end], M2[end], M3[end]]

		# compute residual
		Ftemp = ForwardDiff.gradient(M -> W(M), Mtemp)
					
		# update
		delta_m = -J \ Ftemp[2:4]

		new_m1 = Mtemp[2] + delta_m[1]
		new_m2 = Mtemp[3] + delta_m[2]
		new_m3 = Mtemp[4] + delta_m[3]

		Y = ForwardDiff.gradient(M -> W(M), [a0,new_m1,new_m2,new_m3])[2:4] .- Ftemp[2:4]
		J += ((Y - J*delta_m) * delta_m')/(delta_m' * delta_m)

		# check termination
		Fnew = ForwardDiff.gradient(M -> W(M), [a0,new_m1,new_m2,new_m3])
		epsilon = norm(Fnew[2:4])

		# save data
		println("gamma = $(gamma)")
		println("Step $(nit): (m1,m2,m3) = ($(new_m1),$(new_m2),$(new_m3))")

		push!(M1,new_m1); push!(M2,new_m2); push!(M3,new_m3)
    end

    println("Iterations = $(nit)/$(max_nit)")

    return M1[end],M2[end],M3[end]
 
end


#

function incs_m3(model::String,moduli::String,gamma::Float64,x::Vector{Float64})

    s_vals = range(0.05^2, 0.35^2, length=20)
    Ms = zeros(Float64, 3,length(s_vals))

    # initial moduli
    a0 = 10.

    Ms[1,:] .= a0
    c1_0 = 0.01
    c2_0 = 0.01

    # main loop
    for (s0_idx,s0) in enumerate(s_vals)
		println("s=$(s0)")

		initial_m1 = s0_idx == 1 ? c1_0 : Ms[2,s0_idx-1]
		initial_m2 = s0_idx == 1 ? c2_0 : Ms[3,s0_idx-1]

		M1,M2 = broyden_2d(s0,model,moduli,gamma,x,[a0,initial_m1,initial_m2])
		println()

		Ms[2,s0_idx] = M1
		Ms[3,s0_idx] = M2
    end

    # fit: c[1] + c[2]x + c[3]x^2 + ... + c[n]x^(n-1) + ...
    deg = 4

    vmm = hcat([s_vals.^i for i in 0:deg]...)
    cf1 = vmm \ Ms[2,:] 
    cf2 = vmm \ Ms[3,:]
    #==
    resid1 = vmm*cf1 .- Ms[2,:]
    resid2 = vmm*cf2 .- Ms[3,:]
    println("Max residual: C1 = $(maximum(abs.(resid1)))")
    println("Max residual: C2 = $(maximum(abs.(resid2)))")
    ==#
    return cf1,cf2, Ms[2,:],Ms[3,:]

end 

function incs_m4(model::String,moduli::String,gamma::Float64,x::Vector{Float64})

    s_vals = range(0.05^2, 0.35^2, length=20)
    Ms = zeros(Float64, 4,length(s_vals))

    # initial moduli
    a0 = 10.

    Ms[1,:] .= a0
    c1_0 = 0.01
    c2_0 = 0.01
	c3_0 = 0.01

    # main loop
    for (s0_idx,s0) in enumerate(s_vals)
		println("s=$(s0)")

		initial_m1 = s0_idx == 1 ? c1_0 : Ms[2,s0_idx-1]
		initial_m2 = s0_idx == 1 ? c2_0 : Ms[3,s0_idx-1]
		initial_m3 = s0_idx == 1 ? c3_0 : Ms[4,s0_idx-1]

		M1,M2,M3 = broyden_3d(s0,model,moduli,gamma,x,[a0,initial_m1,initial_m2,initial_m3])
		println()

		Ms[2,s0_idx] = M1
		Ms[3,s0_idx] = M2
		Ms[4,s0_idx] = M3
    end

    # fit: c[1] + c[2]x + c[3]x^2 + ... + c[n]x^(n-1) + ...
    deg = 4

    vmm = hcat([s_vals.^i for i in 0:deg]...)
    cf1 = vmm \ Ms[2,:] 
    cf2 = vmm \ Ms[3,:]
	cf3 = vmm \ Ms[4,:]
    
	return cf1,cf2,cf3, Ms[2,:],Ms[3,:],Ms[4,:]

end 
