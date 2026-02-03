import ODEsolvers
import numpy as np
import matplotlib.pyplot as plt

def f(t,y):
    return -0.5*(y-1)

def exact_sol(t):
    return 1-np.exp(-0.5*t)


#for local error, best to plot for multiple timesteps
#local_error_fe returns vector of errors for each time t^k given fixed dt
#to plot it, let's use the maximum norm, |local_error_vector| = max_k|e_k|
timesteps= np.arange(0.1,1,0.1)
local_error_norms = []
for dt in timesteps:
    current_timerange = np.arange(0,5,dt)
    local_error_vector = ODEsolvers.local_error_fe(exact_sol=exact_sol, timerange=current_timerange,ode=f)
    local_error_norms.append(float(max(local_error_vector)))
#print(local_error_norms)
#plt.plot(timesteps,local_error_norms)
#plt.show()
#let's implement RK3
c= np.array([0,0.5,1])
b = np.array([1/6,2/3,1/6])
A = np.array([
  [0,0,0],
  [0.5,0,0],
  [-1,2,0]])
tvals=np.arange(0,5,0.05)
RK_sol = ODEsolvers.general_explicit_RK(A,b,c,0,tvals,f)
#plt.plot(tvals,RK_sol)
#plt.show()

#let's try implicit euler now
implicit_eulersol = ODEsolvers.backward_euler(tvals,f,0)
plt.plot(tvals,implicit_eulersol)
plt.plot(tvals,exact_sol(tvals))
plt.show()

######test our forward euler system solver

import numpy as np
import matplotlib.pyplot as plt

# System
def f_system(t, y):
    y1, y2 = y
    dy1 = -y1
    dy2 = -2*y2
    return np.array([dy1, dy2])


tvals = np.arange(0, 2.1, 0.1)

# initial condition
y0 = np.array([1.0, 2.0])


sol = forward_euler_systems(tvals, f_system, y0)

# Exact solution
exact = np.array([np.exp(-tvals), 2*np.exp(-2*tvals)]).T  # shape (len(tvals), 2)

# Print first few for sanity
for i, t in enumerate(tvals[:5]):
    print(f"t={t:.1f}, FE={sol[i]}, Exact={exact[i]}")

# Plot
plt.plot(tvals, sol[:,0], 'o-', label='FE y1')
plt.plot(tvals, sol[:,1], 'o-', label='FE y2')
plt.plot(tvals, exact[:,0], '-', label='Exact y1')
plt.plot(tvals, exact[:,1], '-', label='Exact y2')
plt.xlabel('t')
plt.ylabel('y')
plt.legend()
plt.show()
