
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve




def forward_euler(timerange,ode,initial_condition):
    #plug in a list of times in which to solve the ode
    solutionvalues = [initial_condition]
    timestep = timerange[1]-timerange[0] #only for uniform grids now, put this in loop for adaptive

    for i in range(1,len(timerange)):
        prev_sol = solutionvalues[i-1]
        new_sol = prev_sol + timestep*ode(timerange[i-1],prev_sol)
        solutionvalues.append(new_sol)
    return solutionvalues

#now to solve systems of ODE's
#  (y'_1(t),...,y'_n(t)) = (f_1(t,y_1,...,y_n), ... f_n(t,y_1,...,y_n))
#innput initial condition as vector, ode is also a vector (?)

#output: 2d array where row is timestep, column is y1,y2,y3,...
def forward_euler_systems(timerange,ode,initial_condition):
    timestep = timerange[1] - timerange[0] #uniform grid for now
    #initialize the solutionmatrix, put initial condition as first row
    solutionmatrix = np.zeros((len(timerange), len(initial_condition)))
    solutionmatrix[0,:] = initial_condition
    for i in range(1,len(timerange)):
        prev_solvec = solutionmatrix[i-1,:]
        new_solvec = prev_solvec + timestep * ode(timerange[i-1], prev_solvec)
        solutionmatrix[i,:] = new_solvec
    return solutionmatrix

#implicit method: use for stiff systems, this one is not symplectic
def backward_euler(timerange,ode,initial_condition):
    solutionvalues = [initial_condition]
    timestep = timerange[1]-timerange[0]
    for i in range(1,len(timerange)):
        y_prev = solutionvalues[i-1]
        t_next = timerange[i]
        y_next = fsolve(lambda z: z - y_prev - timestep * ode(t_next, z),y_prev)[0]
        #must solve the system y(k+1) - dtf(y(k+1)) - y^k = 0
        solutionvalues.append(y_next)
    return solutionvalues

def backward_euler_systems(timerange,ode,initial_condition):
    timestep = timerange[1]-timerange[0]
    solutionmatrix = np.zeros((len(timerange), len(initial_condition)))
    solutionmatrix[0,:] = initial_condition
    for i in range(1,len(timerange)):
        prev_solvec = solutionmatrix[i-1,:]
        t_next = timerange[i]
        y_next = fsolve(lambda z: z - prev_solvec - timestep * ode(t_next, z),prev_solvec)
        solutionmatrix[i,:] = y_next
    return solutionmatrix
#trap rule also A stable, and works well for hamiltonian systems
#  (nuance? only for skew_symm systems maybe (like harm oscillator)? -> do more research)
def trapezoidal_rule_systems(timerange,ode,initial_condition):
    #y(k) = y(k-1) + dt/2 * (f(y(k)) + f(y(k-1)))
    timestep = timerange[1] - timerange[0]
    solutionmatrix = np.zeros((len(timerange),len(initial_condition)))
    solutionmatrix[0,:] = initial_condition
    for i in range(1,len(timerange)):
        prev_solvec = solutionmatrix[i-1,:]
        t_prev = timerange[i-1]
        t_next = timerange[i]
        y_next = fsolve(lambda z: z-prev_solvec-timestep/2 * (ode(t_next,z)+ode(t_prev,prev_solvec)),prev_solvec)
        solutionmatrix[i,:] = y_next
    return solutionmatrix

#implement a general RK function
#inputs should be butcher tableau, initial condition, the ode, timerange

def general_explicit_RK(A,b,c,initial_condition,timerange,ode):
    #for explicit RK, no need for solving nonlinear systems
    #b is the vector of weights, c are the points in [0,1] for numerical integration
    #!! must be numpy arrays for the scalar product later on!!
    #and A are the coefficients used in the calculation of the stages
    #note that the A in the butcher tableau is then lower triangular
    #but for the stage calculation it is easiest to use full A, 0's and all
    # input: each sublist has entries needed for that stage
    #A = np.array( [
    #    [0,0,0],        # stage 1: no previous stages
    #    [1,0,0],     # stage 2: depends on stage 1
    #    [1,1,0]     # stage 3: depends on stages 1 and 2
    #])
    
    timestep = timerange[1]-timerange[0] #uniform grid for now
    solution_vector = [initial_condition]
    number_of_stages = len(b)

    for k in range(1,len(timerange)):
        #compute the stages first, using current sol solution_vector[k]
        #(eps1,...,epsJ) = (y^k,...,y^k) + dt* A (f(eps1,tk),f(eps2,tk+c1*dt))
        #idea: first we do eps1 = solution_vector[k] + dt* (0,0,0)*(0,0,0)
        #then we have stage 1, so
        #eps2 = solution_vect[k] + dt* (a21,0,0)* (f(eps1),0,0)
        #eps3= sol_vect[k] + dt*(a31,a32,0)*(f(eps1),f(eps2),0) etc
        yprev = solution_vector[k-1]
        ode_vector = np.zeros(number_of_stages)
        for stage_index in range(0,number_of_stages):
            stage = yprev+timestep*(A[stage_index,:] @ ode_vector)
            ode_vector[stage_index] = ode(timerange[k-1]+c[stage_index]*timestep, stage)
        y_next =  yprev + timestep*(np.dot(b,ode_vector)) 
        solution_vector.append(float(y_next))
        

    return solution_vector

def global_error(exact_sol,solutions):
    #must have the same grid!
    return [float(exact_sol[i] - solutions[i]) for i in range(0,len(solutions))]

def local_error_fe(exact_sol, timerange,ode):
    #plug in exact sol in num scheme
    #y(t^k+1)-(y(t^k) + dt*f(y(t^k),t^k))
    local_error_vector = []
    timestep = timerange[1]-timerange[0]
    for t in range(1,len(timerange)):
        e = exact_sol(timerange[t])-(exact_sol(timerange[t-1] + timestep* ode(timerange[t-1],exact_sol(timerange[t-1]))))
        local_error_vector.append(e)                   
    return local_error_vector