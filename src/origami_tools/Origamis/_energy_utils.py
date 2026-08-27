from ..Utils._types import Number
import numpy as np

k=1.0

def general_U_trac(k : list[Number]=[k]):
    # k_l = k  # stiffness for translationnal energy
    # if dl > 0:
    #     k_l *= 10*dl
    if len(k) == 1:
        def U_trac(l : Number, l0 : Number):
            return 1/2 * k[0] * (l - l0)**2 / l0
        return U_trac
    elif len(k) == 3:
        # print("k", k)
        def U_trac2(l : Number, l0 : Number):

            lcrit = (2 * k[0] * l0)/(2 * k[0] + k[1])
            if k[1] == 0 and k[2] == 0:
                lcrit = 0.01
            beta = np.where(l >= lcrit or lcrit == 0, 0, np.arccos(l / lcrit))
            # print(beta, l, l0, lcrit)
            U = l0 * (k[0] / 2 * (1 - l / (l0 * np.cos(beta)))**2 + k[1] / 4 * (l * np.tan(beta) / l0)**2 + k[2] / 8 * (l * np.tan(beta) / l0)**4)
            # print(U, l, l0, beta, (1 - l / (l0 * np.cos(beta))))
            return U
        return U_trac2     
    else :
        def U_trac3(l : Number, l0 : Number):
            return 1
        return U_trac3     

def general_dU_trac(k: list[Number]=[k]):
    # if dl > 0:
    #     k_l *= 10*dl
    if len(k) == 1:
        def U_trac(l, derivl, l0):
            return k[0] * (l - l0) * derivl
        return U_trac
    elif len(k) == 3:
        def U_trac2(l, derivl, l0):
            lcrit = (2 * k[0] * l0)/(2 * k[0] + k[1])
            if k[1] == 0 and k[2] == 0:
                lcrit = 0
            beta = np.where(l >= lcrit, 0, np.arccos(l / lcrit))
            dbeta = np.where(l >= lcrit, 0, -derivl / (lcrit * np.sqrt(1 - (l / lcrit)**2)))

            # print(beta, dbeta, l, l0, lcrit)

            dU_dl = (-2*k[0]*l0**2*(l0*np.cos(beta) - l)*(l*np.sin(beta)*dbeta + np.cos(beta)*derivl) + k[1]*l0**2*(l*dbeta + np.sin(beta)*np.cos(beta)*derivl)*l*np.sin(beta) + k[2]*(l*dbeta/np.cos(beta) + np.sin(beta)*derivl)*l**3*np.sin(beta)**3/np.cos(beta))/(2*l0**3*np.cos(beta)**3)
            # dU_dl = l0*(-k[0]*(1 - l/(l0*np.cos(beta)))*derivl/(l0*np.cos(beta)) + k[1]*l*np.tan(beta)**2*derivl/(2*l0**2) + k[2]*l**3*np.tan(beta)**4*derivl/(2*l0**4))
            return dU_dl
        return U_trac2
    else :
        def U_trac3(l, derivl, l0):
            return 1
        return U_trac3
    

def general_d2U_trac(k=k):
    k_l = k  # stiffness for translationnal energy
    # if dl > 0:
    #     k_l *= 10*dl
    def d2U_trac(dl, derivl, d2l):
        return k_l * (derivl**2 + dl * d2l)
    return d2U_trac

def general_U_rot(k : list[Number] = [k*5*10**-5]):
    
    if len(k) == 1:
        def U_rot(theta : Number, theta_0 : list[Number]):
            return 0.5 * k[0] * (theta - theta_0[0])**2
        return U_rot
    
    elif len(k) == 2:
        def U_rot2(theta : Number, theta_0 : list[Number]):
            U = 0.5 * k[0] * (theta - theta_0[0]) ** 2
            if theta < theta_0[1]:
                U += 0.25 * k[1] * (theta - theta_0[1]) ** 4
            return U
        return U_rot2

    elif len(k) == 4:
        def U_rot4(theta : Number, theta_0 : list[Number]):
            U = 0
            for i in range(3):
                U += 1/(2 + i) * k[i] * (theta - theta_0[0])**(2+i)

            U += np.where(theta < theta_0[1], 1/4 * k[3] * (theta - theta_0[1])**4, 0)
            return U
        return U_rot4
    else :
        def U_rot3(theta : Number, theta_0 : list[Number]):
            return 1
        return U_rot3   

def general_dU_rot(k : list[Number] = [k*5*10**-5]):
    
    if len(k) == 1:
        def U_rot(theta : Number, dtheta : Number, theta_0 : list[Number]):
            return k[0] * (theta - theta_0[0]) * dtheta
        return U_rot
    
    elif len(k) == 2:
        def U_rot2(theta : Number, dtheta : Number, theta_0 : list[Number]):
            U = k[0] * (theta - theta_0[0])
            if theta < theta_0[1]:
                U += k[1] * (theta - theta_0[1]) ** 3
            return U * dtheta
        return U_rot2
    
    elif len(k) == 4:
        def U_rot4(theta : Number, dtheta : Number, theta_0 : list[Number]):
            U = 0
            for i in range(3):
                U += k[i] * (theta - theta_0[0])**(1+i)
            if theta < theta_0[1]:
                U += k[3] * (theta - theta_0[1])**3
            return U * dtheta
        return U_rot4

def general_d2U_rot(k : list[Number] = [k*5*10**-5]):

    if len(k) == 1:
        def U_rot(theta : Number, dtheta : Number, d2theta : Number, theta_0 : list[Number]):
            return k[0] * ((theta - theta_0[0]) * d2theta + dtheta**2)
        return U_rot
    
    elif len(k) == 2:
        def U_rot2(theta : Number, dtheta : Number, d2theta : Number, theta_0 : list[Number]):
            U = k[0] * ((theta - theta_0[0]) * d2theta + dtheta**2)
            if theta < theta_0[1]:
                U += k[1] * ((theta - theta_0[1])**3 * d2theta + 3 * (theta - theta_0[1])**2 * dtheta**2)
            return U 
        return U_rot2

    elif len(k) == 4:
        def U_rot4(theta : Number, dtheta : Number, d2theta : Number, theta_0 : list[Number]):
            U = 0
            for i in range(3):
                U += k[i] * ((theta - theta_0[0])**(1+i) * d2theta + (1 + i) * (theta - theta_0[0])**i * dtheta**2)
            if theta < theta_0[1]:
                U += k[3] * ((theta - theta_0[1])**3 * d2theta + 3 * (theta - theta_0[1])**2 * dtheta**2)
            return U 
        return U_rot4


