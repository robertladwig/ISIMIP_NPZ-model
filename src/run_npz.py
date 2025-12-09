import numpy as np
import pandas as pd
import os
from math import pi, exp, sqrt, ceil
from scipy.interpolate import interp1d
from copy import deepcopy
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from numba import jit

def patankar_rg(
        phy_n,
        zoo_n,
        nut_n,
        dt, 
        eps = 0.6, 
        k_g_m = 0.4, # d-1
        k_ra = 0.1, # d-1
        k_rz = 0.1, # d-1
        k_half_n = 0.03, # mg P L-1
        C_gz = 1.5, # m3 g C-1 d-1
        a_ca = 0.04, # g C mg Chl-1
        a_pa = 1.0, # 1 mg P mg Chl-1
        a_pc = 1/40000, # 1 mg P mg C-1

): 


    start_time = datetime.datetime.now()
    
    phy = phy_n 
    zoo = zoo_n 
    nut = nut_n 

    def fun(y, a):
        #"Production and destruction term for a simple linear model."

        phy, zoo, nut,  = y
        eps, k_g_m, k_ra, k_rz, k_half_n, C_gz, a_ca, a_pa, a_pc, = a
        
        k_g = k_g_m * (nut / (k_half_n + nut)) 
        mu = k_g - k_ra

        F_growth = mu * phy
        F_grazing_assim = eps * C_gz * zoo * phy
        F_grazing_egest = (1 - eps) * C_gz * zoo * phy
        F_zoo_mort = k_rz * zoo

        p = [[0, 0, F_growth], # phy
             [a_ca * F_grazing_assim, 0, 0], # zoo
             [a_pa * F_grazing_egest , a_pc * F_zoo_mort, 0]] # nut
        d = [[0, F_grazing_assim, F_grazing_egest], # phy
             [0, 0, F_zoo_mort], # zoo
             [a_pa * F_growth, 0, 0]] # nut

        return p,d

    def solve_mprk(fun, y0, dt, params):
        
        # par https://strang.smhi.se/extraction/units-conversion.html

        len_y0 = len(y0)

        y = np.zeros([len_y0, 1])
        y[:, 0] = y0
        eye = np.identity(len_y0, dtype=bool)
        a = np.zeros_like(eye, dtype=float)
        r = np.zeros_like(a[:, 0], dtype=float)
        

        ci =0
        # Get the production and destruction term:
        
    
        #breakpoint() 
        p0, d0 = fun(y[:, ci],  params)
        #breakpoint()
        p0 = np.asarray(p0)
        d0 = np.asarray(d0)
        

        # Calculate diagonal:
        # a[eye] = dt * d0.sum(1) / y[:, ci] + 1
        eps_floor = 1e-12
        a[eye] = dt * d0.sum(1) / np.maximum(y[:, ci] , eps_floor) + 1
    
        # Calculate non-diagonal:
        c_rep = np.broadcast_to(y[:, ci], (len_y0, len_y0))
        a[~eye] = -dt * p0[~eye] / c_rep[~eye]
    
        # Something:
        r[:] = y[:, ci] + dt* p0.sum(axis=1) #p0[eye]
    
        # Solve system of equation:
        c0 = np.linalg.solve(a, r)
    
        # Run the algorithm a second time:
        # Get the production and destruction term:
        p, d = fun(c0,  params)
        p = np.asarray(p)
        d = np.asarray(d)
    
        # Calculate the mean value of the terms:
        p = 0.5 * (p0 + p)
        d = 0.5 * (d0 + d)
    
        # Calculate diagonal:
        # a[eye] = dt * d.sum(1) / c0 + 1
        eps_floor = 1e-12
        a[eye] = dt * d.sum(1) / np.maximum(c0, eps_floor) + 1
    
        # Calculate non-diagonal:
        c_rep = np.broadcast_to(c0, (len_y0, len_y0))
        a[~eye] = -dt * p[~eye] / c_rep[~eye]
    
        # Something:
        # r[:] = y[:, ci] + dt*p[eye]
        r[:] = y[:, ci] + dt * p.sum(axis=1)

    
        # Solve system of equation:
        y = np.linalg.solve(a, r)
        
        #breakpoint()
        # breakpoint()
        return [y]
    

    
    

    mprk_res = solve_mprk(fun, y0 =  [phy, zoo, nut], dt = dt,
                          params = [eps, k_g_m, k_ra, k_rz, k_half_n, C_gz, a_ca, a_pa, a_pc])
    phy, zoo, nut = mprk_res[0]

    end_time = datetime.datetime.now()
    print("wq production and consumption: " + str(end_time - start_time))
    
    dat = {'phy': phy,
           'zoo': zoo,
           'nut': nut
           }

    
    return dat



phy = 1.0 
zoo = 0.05
nut = 0.02

phy_history = []
zoo_history = []
nut_history = []

n_time = 365 * 1

for i in range(n_time):
    res = patankar_rg(phy, zoo, nut, dt = 1)
    phy = res['phy']
    zoo = res['zoo']
    nut = res['nut']
    phy_history.append(phy)
    zoo_history.append(zoo)
    nut_history.append(nut)
    print(f"Day {i+1}: phy={phy:.4f}, zoo={zoo:.4f}, nut={nut:.4f}")


zoo_plot =  [x * 1 for x in zoo_history]
plt.figure(figsize=(10, 6))
plt.plot(range(1, n_time+1), phy_history, label='Phytoplankton')
plt.plot(range(1, n_time+1), zoo_plot, label='Zooplankton')
plt.plot(range(1, n_time+1), nut_history, label='Nutrients')
plt.xlabel('Days')
plt.ylabel('Concentration (mg/L)')
plt.legend()
plt.show()  