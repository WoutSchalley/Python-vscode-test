
import matplotlib.pyplot as plt
import numpy as np

#the nonlinear solvers used for the implicit methods


#don't think this one is very useful for ode's tho
def scalar_newton(f,Df,initial_guess,epsilon,maxiter):
    #x(k+1) = x(k) + f(x_k)/f'(x_k)
    #returns final iter and list of total iterations for analysis purposes
    iteration = 0
    solution_vector = [initial_guess]
    while iteration < maxiter:
        if abs(f(solution_vector[iteration])) <= epsilon:
            break
        prev_x = solution_vector[iteration]
        next_x = prev_x - f(prev_x)/Df(prev_x)
        solution_vector.append(next_x)
        iteration += 1
    return solution_vector[len(solution_vector)-1],solution_vector

#functional iteration: use for non-stiff systems
#directly vectorize it he
def functional_iteration():
    pass


#test by solving x^2-1 = 0
def equation(x):
    return x**2-1
def fprime(x):
    return 2*x

solvect = scalar_newton(equation,fprime,-0.5,0.01,100)[1]
iterations = [x for x in range(0,len(solvect))]
plt.plot(iterations,solvect)
plt.show()