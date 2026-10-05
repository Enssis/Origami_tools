from ..Utils._types import Number
import numpy as np

k=1.0

def general_U_comp(stiff_params : dict[str, Number] = {'k': k, 'k_f1': 0.0, 'k_f3': 0.0}):
    """ 
    Return a function that computes the translational energy U_comp for a given length l and rest length l0, based on the provided stiffness parameters. This energy function is taken from the paper of Masana et al. : Masana, R. and Daqaq, M. F. (2024). Quasi-static behavior of a pair of serially-connected Kresling Origami springs. International Journal of Solids and Structures, 298 :112877.

    Parameters
    ----------
    stiff_params : dict[str, Number], optional
        A dictionary containing the stiffness parameters:
        - 'k': stiffness of compression spring (default is 1.0)
        - 'k_f1': stiffness of linear part of buckling spring (default is 0)
        - 'k_f3': stiffness of non linear part of buckling spring (default is 0)
    
    Returns
    -------
    function
        A function U_comp(l, l0) that computes the translational energy for a given length l and rest length l0.
    """
    # Used to determine if the buckling spring is used or not. If both k_f1 and k_f3 are zero, then the buckling spring is not used.
    type_mult = 0.0 if stiff_params["k_f1"] == 0 and stiff_params["k_f3"] == 0 else 1.0


    def U_comp(l : Number, l0 : Number):

        lcrit = (2 * stiff_params["k"] * l0)/(2 * stiff_params["k"] + stiff_params["k_f1"])
        # print(l, lcrit)
        # print(l >= lcrit or lcrit == 0)
        beta = np.where(l >= lcrit or lcrit == 0, 0, type_mult * np.arccos(min(l / lcrit, 1.0)))
        U = l0 * (stiff_params["k"] / 2 * (1 - l / (l0 * np.cos(beta)))**2 + stiff_params["k_f1"] / 4 * (l * np.tan(beta) / l0)**2 + stiff_params["k_f3"] / 8 * (l * np.tan(beta) / l0)**4)
        return U
    return U_comp   


def general_dU_comp(stiff_params : dict[str, Number] = {'k': k, 'k_f1': 0, 'k_f3': 0}):
        def dU_comp(l, derivl, l0):
            lcrit = (2 * stiff_params["k"] * l0)/(2 * stiff_params["k"] + stiff_params["k_f1"])
            if stiff_params["k_f1"] == 0 and stiff_params["k_f3"] == 0:
                lcrit = -0.01
            beta = np.where(l >= lcrit, 0, np.arccos(max(min(l / lcrit, 1.0),0.0)))
            dbeta = np.where(l >= lcrit, 0, -derivl / (lcrit * np.sqrt(max(1e-5, 1 - (l / lcrit)**2))))

            # print(beta, dbeta, l, l0, lcrit)

            dU_dl = (-2*stiff_params["k"]*l0**2*(l0*np.cos(beta) - l)*(l*np.sin(beta)*dbeta + np.cos(beta)*derivl) + stiff_params["k_f1"]*l0**2*(l*dbeta + np.sin(beta)*np.cos(beta)*derivl)*l*np.sin(beta) + stiff_params["k_f3"]*(l*dbeta/np.cos(beta) + np.sin(beta)*derivl)*l**3*np.sin(beta)**3/np.cos(beta))/(2*l0**3*np.cos(beta)**3)
            # dU_dl = l0*(-stiff_params["k"]*(1 - l/(l0*np.cos(beta)))*derivl/(l0*np.cos(beta)) + stiff_params["k_f1"]*l*np.tan(beta)**2*derivl/(2*l0**2) + stiff_params["k_f3"]*l**3*np.tan(beta)**4*derivl/(2*l0**4))
            return dU_dl
        return dU_comp
    

def general_d2U_trac(stiff_params : dict[str, Number] = {'k': k, 'k_f1': 0, 'k_f3': 0}):
    k_l = stiff_params["k"]  # stiffness for translationnal energy
    # if dl > 0:
    #     k_l *= 10*dl
    def d2U_trac(dl, derivl, d2l, l0):
        return k_l * (derivl**2 + dl * d2l)
    return d2U_trac

def general_U_tor(stiff_params : dict[str, Number] = {'J_1': 0.0, 'J_2': 0.0, 'J_3': 0.0, 'J_crit' : 0.0, 'theta_crit' : 0.0}):
    """
    Return a function that computes the rotational energy U_rot for a given angle theta and rest angle theta_0, based on the provided stiffness parameters. This energy function is taken from the paper of Masana et al. : Masana, R. and Daqaq, M. F. (2024). Quasi-static behavior of a pair of serially-connected Kresling Origami springs. International Journal of Solids and Structures, 298 :112877.

    Parameters
    ----------
    stiff_params : dict[str, Number], optional
        A dictionary containing the stiffness parameters:
        - 'J_1': stiffness of linear part of rotational spring (default is 0)
        - 'J_2': stiffness of quadratic part of rotational spring (default is 0)
        - 'J_3': stiffness of cubic part of rotational spring (default is 0)
        - 'J_crit': stiffness of critical part of rotational spring (default is 0)
        - 'theta_crit': critical angle for the rotational spring (default is 0)
    
    Returns
    -------
    function
        A function U_rot(theta, theta_0) that computes the rotational energy for a given angle theta and rest angle theta_0.    
    """
    def U_tor(theta : Number, theta_0 : Number):
        U = 0
        J = [stiff_params["J_1"], stiff_params["J_2"], stiff_params["J_3"]]
        for i in range(3):
            U += 1/(2 + i) * J[i] * (theta - theta_0)**(2+i)

        U += np.where(theta < stiff_params["theta_crit"], 1/4 * stiff_params["J_crit"] * (theta - stiff_params["theta_crit"])**4, 0)
        return U
    return U_tor
 

def general_dU_tor(stiff_params : dict[str, Number] = {'J_1': 0.0, 'J_2': 0.0, 'J_3': 0.0, 'J_crit' : 0.0, 'theta_crit' : 0.0}):
    
    def dU_tor(theta : Number, dtheta : Number, theta_0 : Number):
        U = 0
        J = [stiff_params["J_1"], stiff_params["J_2"], stiff_params["J_3"]]
        for i in range(3):
            U += J[i] * (theta - theta_0)**(1+i)
        if theta < stiff_params["theta_crit"]:
            U += stiff_params["J_crit"] * (theta - stiff_params["theta_crit"])**3
        return U * dtheta
    return dU_tor

def general_d2U_rot(stiff_params : dict[str, Number] = {'J_1': 0.0, 'J_2': 0.0, 'J_3': 0.0, 'J_crit' : 0.0, 'theta_crit' : 0.0}):

    # if len(k) == 1:
    #     def U_rot(theta : Number, dtheta : Number, d2theta : Number, theta_0 : list[Number]):
    #         return k[0] * ((theta - theta_0[0]) * d2theta + dtheta**2)
    #     return U_rot
    
    # elif len(k) == 2:
    #     def U_rot2(theta : Number, dtheta : Number, d2theta : Number, theta_0 : list[Number]):
    #         U = k[0] * ((theta - theta_0[0]) * d2theta + dtheta**2)
    #         if theta < theta_0[1]:
    #             U += k[1] * ((theta - theta_0[1])**3 * d2theta + 3 * (theta - theta_0[1])**2 * dtheta**2)
    #         return U 
    #     return U_rot2

    # elif len(k) == 4:
    def U_rot4(theta : Number, dtheta : Number, d2theta : Number, theta_0 : Number):
        U = 0
        for i in range(3):
            U += k[i] * ((theta - theta_0[0])**(1+i) * d2theta + (1 + i) * (theta - theta_0[0])**i * dtheta**2)
        if theta < theta_0[1]:
            U += k[3] * ((theta - theta_0[1])**3 * d2theta + 3 * (theta - theta_0[1])**2 * dtheta**2)
        return U 
    return U_rot4


