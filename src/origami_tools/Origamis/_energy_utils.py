
k=1.0

def general_U_rot(k=k*5*10**-5):
    def U_rot(dtheta):
        return 1/2 * k * (dtheta)**2
    return U_rot

def general_U_trac(k=k):
    k_l = k  # stiffness for translationnal energy
    # if dl > 0:
    #     k_l *= 10*dl
    def U_trac(dl):
        return 1/2 * k_l * (dl)**2
    return U_trac

def general_dU_trac(k=k):
    k_l = k  # stiffness for translationnal energy
    # if dl > 0:
    #     k_l *= 10*dl
    def U_trac(dl, derivl):
        return k_l * dl * derivl
    return U_trac


def general_dU_rot(k=k*5*10**-5):
    def U_trac(dtheta, deriv_theta):
        return k * dtheta * deriv_theta
    return U_trac

def general_d2U_rot(k=k*5*10**-5):
    def d2U_rot(dtheta, deriv_theta, d2theta):
        return k * (deriv_theta**2 + dtheta * d2theta)
    return d2U_rot

def general_d2U_trac(k=k):
    k_l = k  # stiffness for translationnal energy
    # if dl > 0:
    #     k_l *= 10*dl
    def d2U_trac(dl, derivl, d2l):
        return k_l * (derivl**2 + dl * d2l)
    return d2U_trac
