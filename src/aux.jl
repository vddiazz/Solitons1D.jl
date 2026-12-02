using LinearAlgebra
using JLD2
using Plots
using SpecialFunctions
using LoopVectorization

#-------------------- energy

function energy_m2(field_m,field,field_p,out)
    # field_m : field profile at t-1
    # field : field profile at t
    # field_p : field profile at t+1

    dt = 0.0001
    dx = 0.01

    Dx = zeros(Float64, length(field)-2)
    for j in 1:1:length(Dx)
        Dx[j] = (field[j+2]-field[j])/(2*dx)
     end

    Dt = (field_p - field_m)/(2*dt)
    deleteat!(Dt,1)
    deleteat!(Dt,length(Dt))
    
    Edens = zeros(Float64, length(Dx))

    for j in 1:1:length(Dx)
        Edens[j] = 0.5*Dt[j]^2 - 0.5*Dx[j]^2 - (1-field[j]^2)^2
    end

    E = sum(Edens)*dx

    return E
end

function pot_kak_m2(model::String,moduli::String,space::Array{Float64},a,B,gamma)

	dx = space[2] - space[1]
    M = [a,B]

    Vdens = zeros(Float64, length(space))

    @inbounds for idx in eachindex(space)
        Vdens[idx] = W_kak(model,moduli,space[idx],M,gamma)
    end

    return sum(Vdens)*dx
end

function energy_moduli(model::String,moduli::String,space::Array{Float64},M0,dM0)
    
    #--- params
	nm 	= length(M0)
    N 	= length(M0[1])
    dx 	= space[2]-space[1]

	#vs = range(0.0, 0.5, length=50)
	#gamma_vals = 1 ./ sqrt.(1 .- vs .^ 2) 
	#gamma = 2.294157338705618 # v=0.9
	#gamma = 7.088812050083354 # v=0.99
	
	# gamma selection
	if moduli == "aB" || moduli == "pR" || moduli == "pR2"
		gamma = 888.
	elseif moduli == "maB" || moduli == "mpR" ||moduli == "mpR2" || moduli == "mmpR2"
		gamma = 1/sqrt(1-dM0[1][1]^2)
		#gamma = gamma_vals[50] # do gamma_idx+1
	end

    #--- metric and potential
	g 	= zeros(Float64, N,nm,nm)
    T 	= zeros(Float64, N,nm,nm)
	V	= zeros(Float64, N)
	E 	= zeros(Float64, N) 

	a_ref = 10.

	Bgrid = range(-0.3, 0.3, length=3001)
	Vscan = [pot_kak_m2(model, moduli, space, a_ref, B, gamma) for B in Bgrid]
	i     = argmin(Vscan)            # refine with a parabola fit if needed
	B_eq = Bgrid[i]

	V_inf0 = pot_kak_m2(model,moduli,space,a_ref,B_eq,gamma)

	if moduli == "aB" || moduli == "maB"
	
		V_a = zeros(Float64, N)
		V_B =  zeros(Float64, N)
		V_int = zeros(Float64, N)

		println()
		@showprogress 1 "vin = $(dM0[1][1]) -- Computing energy..." for t in 1:N
			e 		= zeros(Float64, nm,length(space))
			Vdens 	= zeros(Float64, length(space))

			Mtemp 	= [M0[i][t] for i in 1:nm] 
			dMtemp 	= [dM0[i][t] for i in 1:nm] 
		
			# densities
    		@inbounds @fastmath for idx in 1:length(space)
        		e[:,idx] 	.= ForwardDiff.gradient(M -> F_kak(model,moduli,space[idx],M,gamma), Mtemp)
				Vdens[idx] 	= W_kak(model,moduli,space[idx],Mtemp,gamma)	
			end		

			# metric, kinetic energy

			@inbounds @fastmath for j in 1:nm, i in 1:nm
    			g[t,i,j] = sum(e[i,:] .* e[j,:])*dx
				T[t,i,j] = 0.5*g[t,i,j]*dMtemp[i]*dMtemp[j]
			end		
	
			V[t] = sum(Vdens)*dx

			V_a[t] = pot_kak_m2(model,moduli,space,M0[1][t],B_eq,gamma) - V_inf0
			V_B[t] = pot_kak_m2(model,moduli,space,a_ref,M0[2][t],gamma) - V_inf0
			V_int[t] = V[t] - V_a[t] - V_B[t] - V_inf0
	
			E[t] = sum(T[t,:,:]) + V[t]

		end
	
		return g,T,V,V_a,V_B,V_int,[V_inf0],E
	
	else
		# m3
	end
end

function incs_gen(model::String,moduli::String,v0::Float64)

	a0 = 10.

	if moduli == "aB"
		b0 = 0.392699*v0^2 + 0.0924209*v0^4 - 0.00654868*v0^6 - 0.00994437*v0^8
		db0 = 0.
		incs = [a0,v0,b0,db0]

	elseif moduli == "pR"
		b0 = 0.5*v0^2 + 0.210507*v0^4 + 0.027428*v0^6 - 0.0302351*v0^8
		db0 = 0.

		incs = [a0,v0,b0,db0]

    elseif moduli == "maB" || moduli == "mpR"
        b0 = 0.
        db0 = 0.

        incs = [a0,v0,b0,db0]

    elseif moduli == "pR2"
        c1_0 = 4.861940150840515e-7 + 0.499995062349751*v0^2 + 0.375160866959093*v0^4 + 0.25917073369996285*v0^6 + 0.19595956529848974*v0^8
        c2_0 = 9.210519999327393e-7 - 7.938368637222118e-6*v0^2 + 0.25019294520496477*v0^4 + 0.23263729413386383*v0^6 + 0.19773611904691807*v0^8

        dc1_0 = 0.
        dc2_0 = 0.

        incs = [a0,v0,c1_0,dc1_0,c2_0,dc2_0]

    elseif moduli == "aBg"
        b0 = 0.
        g0 = 1/sqrt(1-(v0^2))

        db0 = 0.
        dg0 = 0.

        incs = [a0,v0,b0,db0,g0,dg0]

    elseif moduli == "mpR2"
        c1_0 = 0.
        c2_0 = 0.

        dc1_0 = 0.
        dc2_0 = 0.

        # gamma = 1.005 [10]
        #c1_0 = -0.00521927 + 0.49736895*v0^2 + 0.37474798*v0^4 + 0.26031067*v0^6 + 0.19924207*v0^8
        #c2_0 = 2.82896504e-05 - 5.24553526e-03*v0^2 + 2.47972471e-01*v0^4 + 2.33072467e-01*v0^6 + 2.00279185e-01*v0^8
        #gamma_idx = 10

        # gamma = 1.008 [12]
        #c1_0 = -0.00752456 + 0.49619867*v0^2 + 0.37455235*v0^4 + 0.26077059*v0^6 + 0.20077716*v0^8
        #c2_0 = 5.79718888e-05 - 7.57005858e-03*v0^2 + 2.46967410e-01*v0^4 + 2.33252185e-01*v0^6 + 2.01377563e-01*v0^8
        #gamma_idx = 12 

        # gamma = 1.012 [15]
        #c1_0 = -0.0117822 + 0.4940208*v0^2 + 0.37416245*v0^4 + 0.26162433*v0^6 + 0.20348521*v0^8
        #c2_0 = 1.41507546e-04 - 1.18813199e-02*v0^2 + 2.45072669e-01*v0^4 + 2.33552055e-01*v0^6 + 2.03406565e-01*v0^8
        #gamma_idx = 15 

         # gamma = 1.017 [18]
        #c1_0 = -0.01701029 + 0.49131714*v0^2 + 0.37363855*v0^4 + 0.26262251*v0^6 + 0.20678494*v0^8
        #c2_0 = 0.00029572 - 0.01720704*v0^2 + 0.24267613*v0^4 + 0.2338728*v0^6 + 0.20586237*v0^8
        #gamma_idx = 18

        # gamma = 1.02 [20]
        #c1_0 = -0.02104197 + 0.48921021*v0^2 + 0.37320045*v0^4 + 0.26335592*v0^6 + 0.20930207*v0^8
        #c2_0 = 0.00045412 - 0.02133761*v0^2 + 0.24077487*v0^4 + 0.23408375*v0^6 + 0.20772885*v0^8
        #gamma_idx = 20

        # gamma = 1.04 [27]
        #c1_0 = -0.03867812 + 0.47977027*v0^2 + 0.37094624*v0^4 + 0.26608687*v0^6 + 0.22033896*v0^8
        #c2_0 = 0.0015635 - 0.03964133*v0^2 + 0.23191376*v0^4 + 0.23450725*v0^6 + 0.21600341*v0^8
        #gamma_idx = 27

        # gamma = 1.08 [37]
        #c1_0 = -0.07384626 + 0.45988267*v0^2 + 0.36477981*v0^4 + 0.2697157*v0^6 + 0.24010098*v0^8
        #c2_0 = 0.00593671 - 0.07719455*v0^2 + 0.21139638*v0^4 + 0.2336166*v0^6 + 0.23000901*v0^8
        #gamma_idx = 37

        # gamma = 1.15 [49]
        #c1_0 = -0.13298562 + 0.42333129*v0^2 + 0.34967272*v0^4 + 0.26954824*v0^6 + 0.26665964*v0^8
        #c2_0 = 0.02069821 - 0.14282158*v0^2 + 0.16758146*v0^4 + 0.22523732*v0^6 + 0.24818986*v0^8
        #gamma_idx = 49

        # gamma = 2.29
        #c1_0 = -0.47718643 + 0.11059392*v0^2 + 0.12482302*v0^4 + 0.12635369*v0^6 + 0.182721*v0^8
        #c2_0 = 0.44371035 - 0.29421982*v0^2 - 0.24657974*v0^4 - 0.18246625*v0^6 - 0.12000647*v0^8
        #gamma_idx = 0.9

        # gamma = 7.01
        #c1_0 = -0.5610686 + 0.00769293*v0^2 + 0.0079861*v0^4 + 0.00781292*v0^6 + 0.01199181*v0^8
        #c2_0 = 0.7311686 - 0.03461985*v0^2 - 0.03479242*v0^4 - 0.03317832*v0^6 - 0.04838278*v0^8
        #gamma_idx = 0.99

        incs = [a0,v0,c1_0,dc1_0,c2_0,dc2_0]

    elseif moduli == "mmpR2"
        c1_0 = 0.
        c2_0 = 0.

        dc1_0 = 0.
        dc2_0 = 0.

        incs = [a0,v0,c1_0,dc1_0,c2_0,dc2_0]

    elseif moduli == "bpR2"
        b0   = -5.30873174e-05 + 2.58357933e-04*v0^2 + 4.59125252e-04*v0^4 + 3.56828829e-01*v0^6 + 6.06645908e-01*v0^8
        c1_0 = 4.94427517e-05 + 4.99753431e-01*v0^2 + 3.74818104e-01*v0^4 - 7.19306225e-02*v0^6 - 3.36135905e-01*v0^8
        c2_0 = -1.97574663e-05 + 8.84046609e-05*v0^2 + 2.50461125e-01*v0^4 + 3.69042194e-01*v0^6 + 4.66839198e-01*v0^8

        db0   = 0.
        dc1_0 = 0.
        dc2_0 = 0.

        incs = [a0,v0, b0,db0, c1_0,dc1_0, c2_0,dc2_0]

    end

    return incs
end


