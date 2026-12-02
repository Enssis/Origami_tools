from dataclasses import dataclass, field
import numpy as np
import os
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.optimize import minimize_scalar, minimize, shgo, root_scalar

from ..Geometry import *
from ..Utils._types import Number
from ..Utils import rad2deg, deg2rad, rgb_vals_to_hex, deriv_fun, seed_from_string
from . import get_origami_saves_dir
from .. import get_output_path
from ..Pattern import Pattern, base_flap_pattern
from ..LaserParams import ParamList
from ._energy_utils import general_U_tor, general_U_comp, general_dU_comp, general_dU_tor, general_d2U_rot, general_d2U_trac


ORIGAMI_DIR_PATH = get_origami_saves_dir()
OUTPUT_DIR_PATH = get_output_path()

BOUNDED_PHI = True # if True, the angle phi is bounded between 0 and phi_max. If False, the angle phi can take any value in [0; 2pi].


@dataclass
class KOrigami:
    """
    Class representing a Kresling origami (KO) with its geometric parameters and methods to compute its properties. see :ref:`KOrigami` for more informations
    """
    n : int # number of constructing motif
    l_0 : Number # length of the valley fold
    b_0 : Number # length of the mountain fold
    r : Number # radius of cylinder in wich the tower is inscribed
    h1 : Number # first stable height
    h2 : Number # second stable height
    m : Number = 1 # ratio between the upper and lower radius of the tower
    c : Number = 1.0 # direction of rotation (1 -> trigonometric, -1 -> clockwise) 
    e_p : Number = 0.5 # height of a panel
    name : str = ""
    color : str = ""
    inversed : bool = False
    stiffness_params : dict = field(default_factory=dict)
    U_raid = [general_U_tor, general_U_comp]
    dU_raid = [general_dU_tor, general_dU_comp]
    d2U_raid = [general_d2U_rot, general_d2U_trac]

    def __post_init__(self):
        """
            Initialise the Kresling tower with its parameters and compute derived properties such as minimum height, fold lengths, and angles. If certain parameters are not provided, they are calculated based on the given values.
        """
        # Set default name if not provided
        if self.name == "":
            self.name = f"KOrigami_{self.n}_{int(self.l_0 * 10) / 10}_{int(self.b_0 * 10) / 10}_{int(self.r * 10) / 10}_{int(self.m * 100) / 100}"

        self.h1_an = self.h1
        self.h2_an = self.h2

        # Useful parameters
        self.a = 2 * self.r * np.sin(np.pi / self.n)
        self.r_p = self.b_0 * np.sin(alkashi_angle(self.a, self.b_0, self.l_0))

        # 
        if self.stiffness_params == {}:
            self.stiffness_params = {
                "k" : 1.0,
                "k_f1" : 0.0,
                "k_f3" : 0.0,
                "J_1" : 0.0,
                "J_2" : 0.0,
                "J_3" : 0.0,
                "J_crit" : 0.0,
                "theta_crit" : 0.0,
                "k_crit" : 10.0
            } 

        # set default color if not provided. The color is generated based on the tower's name to ensure consistency across different runs.
        if self.color == "":
            seed = seed_from_string(self.name)
            rng_gen = np.random.default_rng(seed=seed)
            self.color = rgb_vals_to_hex((int(rng_gen.integers(0, 255)), int(rng_gen.integers(0, 255)), int(rng_gen.integers(0, 255))))


        # Compute maximum angle and height based on the tower's geometry. These values are derived from the number of folds, fold lengths, and radius, and they represent the limits of the tower's stable configurations.
        self.max_phi = np.pi/self.n * (self.n - 1)
        self.max_h = np.sqrt(self.b_0**2 - self.r ** 2 * (self.m-1)**2)

        self.calculate_stable_heights()


        # Compute angles phi_1 and phi_2 based on the tower's geometry. These angles are derived from the lengths of the folds and the radius of the cylinder in which the tower is inscribed. They represent the angular positions of the two stable configurations of the tower.
        if self.h1 != self.h2:
            temp_acos = np.arccos((self.l_0**2 - self.b_0**2)/(4*self.m*self.r**2*np.sin(np.pi/self.n)))
            self.phi_1 = np.pi/2 + temp_acos
            self.phi_2 = np.pi/2 - temp_acos
        else :
            self.phi_1 = self.phi(self.h1)
            self.phi_2 = self.phi_1

        self.min_h = self.h(self.max_phi)

        self.verbose = False
        self.patron = None
        self.attache = None
        self.volume = None


    @classmethod
    def from_L(cls, L_AC, L_BC, n, r, m=1.0, c=1.0, e_p=0.5, name=""):
        """
        Create a Kresling tower from L_AC, L_BC, n, r, m

        Parameters
        ----------
        l_0 : Number
            length of the valley fold
        b_0 : Number
            length of the mountain fold
        n   : int
            number of elementary pattern
        r   : Number
            radius of the folds
        m   : Number, optional
            ratio between the upper and lower radius of the tower (default is 1.0)
        c : Number, optional
            direction of rotation (1 -> trigonometric, -1 -> clockwise) (default is 1)
        e_p : Number, optional
            thickness of a panel (default is 0.5)
        name : str, optional
            name of the tower (default is KOrigami_{n}_{l_0}_{b_0}_{r}_{m})
        
        Returns
        -------
        KT
            Kresling tower with the given parameters
        
        Examples        
        --------
        >>> KOrigami.from_l0_b0(202.2, 174.6, 8, 90, 1.0)
        KOrigami(n=8, L_AC=202.2, L_BC=174.6, r=90, h1=106.3, h2=166.3, m=1.0, a=69.28203230275509, r_p=68.28203230275509, name='KOrigami_8_202.2_174.6_90_1.0', color='#d9d9d9', inversed=False, chiral=False)

        """

        # Calculation of intermediate lengths and parameters
        a = 2 * r * np.sin(np.pi / n)
        r_p = np.sqrt(L_BC**2 - ((L_AC**2-a**2-L_BC**2)/(2*a))**2)
        x0 = r * np.cos(np.pi / n)
        xC2 = m**2*r**2 - ((L_AC**2 - L_BC**2) / (2 * a))**2

        if xC2 < 0:
            raise(ValueError("The provided parameters do not allow for the construction of a Kresling tower. Please check the values of l_0, b_0, n, r, and m."))
        
        xC = np.sqrt(xC2)

        if (x0 - xC)**2 > r_p**2:
            raise(ValueError("The provided parameters do not allow for the construction of a Kresling tower. Please check the values of l_0, b_0, n, r, and m."))

        h2 = np.sqrt(r_p**2 -(x0 - xC)**2)

        # print(x0, xC, r_p, h2)

        if (x0 + xC)**2 > r_p**2:
            h1 = h2
        else :
            h1 = np.sqrt(r_p**2 - (x0 + xC)**2)

        return cls(n, L_AC, L_BC, r, h1, h2, m, c, e_p, name) 
    
    @classmethod
    def from_h1_h2(cls, h1, h2, n, r, m=1.0, c=1.0, e_p=0.01, name=""):
        """
        Create a Kresling tower from n, r, hs1, hs2, m

        Parameters
        ----------
        hs1 : Number
            first stable height
        hs2 : Number
            second stable height        
        n : int
            number of elementary pattern
        r : Number
            radius of the folds
        m : Number, optional
            ratio between the upper and lower radius of the tower (default is 1.0)
        c : Number, optional
            direction of rotation (1 -> trigonometric, -1 -> clockwise) (default is 1)
        e_p : Number, optional
            thickness of a panel (default is 0.5)
        name : str, optional
            name of the tower (default is KOrigami_{n}_{l}_{b}_{r}_{m})
        
        Returns
        -------
        KOrigami
            Kresling tower with the given parameters
        
        Examples        
        --------
        >>> KOrigami.from_h1_h2(8, 90, 106.3, 166.3, 1.0)
        KOrigami(n=8, l=202.2, b=174.6, r=90, h1=106.3, h2=166.3, m=1.0, a=69.28203230275509, r_p=68.28203230275509, name='KOrigami_8_202.2_174.6_90_1.0', color='#d9d9d9', inversed=False, chiral=False)

        """
        if h1 > h2:
            h1, h2 = h2, h1

        if h2**2 - h1**1 > 4 * m*r**2 * np.cos(np.pi / n):
            raise(ValueError("h1 and h2 values doesn't allow for the construction of a Kresling tower. Please check the values of h1, h2, n, r, and m."))

        base = (h2 ** 2 + h1 ** 2) / 2 + (m**2 + 1) * r ** 2
        change = np.tan(np.pi / n) * np.sqrt(4 * m**2* r**4 * np.cos(np.pi / n)**2 - ((h2 ** 2 - h1 ** 2) / 2) ** 2)
        l_0 = np.sqrt(base + change)
        b_0 = np.sqrt(base - change)
        
        if h1 <= 0:
            h1 = h2

        return cls(n, l_0, b_0, r, h1, h2, m, c, e_p, name) 


    @classmethod
    def from_dh_dphi(cls, dh, dphi, n, r, m=1.0, c=1.0, e_p=0.5, name=""):
        """
        Create a Kresling tower from dh, dphi, n, r, m

        Parameters
        ----------
        dh : Number
            difference of height between the two stable positions
        dphi : Number
            difference of angle between the two stable positions
        n : int
            number of elementary pattern
        r : Number
            radius of the folds
        m : Number, optional
            ratio between the upper and lower radius of the tower (default is 1.0)
        c : Number, optional
            direction of rotation (1 -> trigonometric, -1 -> clockwise) (default is 1)
        e_p : Number, optional
            thickness of a panel (default is 0.5)
        name : str, optional
            name of the tower (default is KOrigami_{n}_{l}_{b}_{r}_{m})

        Returns
        -------
        KOrigami
            Kresling tower with the given parameters
        
        Examples
        --------
        >>> KOrigami.from_dh_dphi(20, np.pi/4, 8, 90, 1.0)
        KOrigami_8_87.3_73.2_40.0_1.0 : n=8, l=87.357717746622, b=73.27092977505829, r=40, h1=46.568542494923804, h2=66.5685424949238, m=1.0

        """

        h2_h1_sq = m* r**2 * np.cos(np.pi/n) * 4 * np.sin(dphi/2) # h2**2 - h1**2
        h1 = (h2_h1_sq - dh**2) / (2 * dh)
        h2 = h1 + dh

        return cls.from_h1_h2(h1, h2, n, r, m=m, c=c, e_p=e_p, name=name) 

    @classmethod
    def from_dict(cls, d, name=""):
        """
        Create a Kresling tower from a dictionary
        :param d: dictionary with the parameters of the tower
        :return: Kresling tower
        """
        return cls(d["n"], d["l_0"], d["b_0"], d["r"], d["h1"], d["h2"], d["m"], d["c"], d["e_p"], name, d["color"], d["inversed"], d['stiffness_params']) 


    @classmethod
    def random(cls, range_n=(3, 20), range_dh=(0, 20), range_dphi=(np.pi/2, 3*np.pi/2), range_r=(5, 100), range_m=(0.2, 1), rand_c=0, name="", seed=None):
        """
        Create a random Kresling tower with the given parameters

        Parameters
        ----------
        range_n : tuple, optional
            range of the number of elementary pattern (default is (3, 20))
        range_dh : tuple, optional
            range of the difference of height between the two stable positions (default is (0, 20))
        range_dphi : tuple, optional
            range of the difference of angle between the two stable positions (default is (np.pi/2, 3*np.pi/2))
        range_r : tuple, optional
            range of the radius of the folds (default is (5, 100))
        range_m : tuple, optional
            range of the ratio between the upper and lower radius of the tower (default is (0.2, 1))
        rand_c : int, optional
            if 0, the direction of rotation is random, if 1, the direction of rotation is trigonometric, if -1, the direction of rotation is clockwise (default is 0)
        name : str, optional
            name of the tower (default is KOrigami_{n}_{l}_{b}_{r}_{m})
        seed : int, optional
            seed for the random number generator (default is None)

        Returns
        -------
        KOrigami
            Kresling tower with the given parameters

        Raises
        ------
        ValueError
            If a random Kresling tower could not be generated with the given parameters after 100 attempts
        """
        # verify that the ranges are valid
        rng = np.random.default_rng(seed)
        if range_r[0] is None or range_r[1] is None:
            range_r = (5, 100)
        if range_dh[0] is None or range_dh[1] is None:
            range_dh = (0, 20)
        if range_dphi[0] is None or range_dphi[1] is None:
            range_dphi = (np.pi/2, 3*np.pi/2)
        if range_n[0] is None or range_n[1] is None:
            range_n = (3, 20)
        if range_m[0] is None or range_m[1] is None:
            range_m = (0.2, 1)

        # Try to generate a random Kresling tower with the given parameters
        for _ in range(100): 
            n = rng.integers(range_n[0], range_n[1] + 1)
            dh = rng.uniform(range_dh[0], range_dh[1])
            dphi = rng.uniform(range_dphi[0], range_dphi[1])
            r = rng.uniform(range_r[0], range_r[1])
            m = rng.uniform(range_m[0], range_m[1])
            c = rng.choice([-1, 1]) if rand_c == 0 else rand_c

            h2_h1_sq = m* r**2 * np.cos(np.pi/n) * 4 * np.sin(dphi/2) # h2**2 - h1**2
            h1 = (h2_h1_sq - dh**2) / (2 * dh)
            h2 = h1 + dh

            # if the generated parameters are valid, return a new Kresling tower
            if h2**2 - h1**1 < 4 * m*r**2 * np.cos(np.pi / n):
                return cls.from_h1_h2(h1, h2, n, r, m=m, c=c, name=name) # type: ignore
        else:
            raise ValueError("Could not generate a random Kresling tower with the given parameters")

    @classmethod
    def from_h0_phi0(cls, h0, phi0, n, r, m=1.0, c=1.0, e_p=0.5, name=""):
        """
        Create a Kresling tower from h0, phi0, n, r, m like in the papers of Masana et al. 

        Parameters
        ----------
        h0 : Number
            height of the tower
        phi0 : Number
            angle of the tower
        n : int
            number of elementary pattern
        r : Number
            radius of the folds
        m : Number, optional
            ratio between the upper and lower radius of the tower (default is 1.0)
        c : Number, optional
            direction of rotation (1 -> trigonometric, -1 -> clockwise) (default is 1)
        e_p : Number, optional
            thickness of a panel (default is 0.5)
        name : str, optional
            name of the tower (default is KOrigami_{n}_{l}_{b}_{r}_{m})
        """
        if phi0 < 0 or phi0 > np.pi:
            raise ValueError(f"phi0 must be between 0 and pi")
        
        A = Point(r * np.cos(np.pi/n), -r * np.sin(np.pi/n), 0)
        B = Point(r * np.cos(np.pi/n), r * np.sin(np.pi/n), 0)
        C = Point(r * np.cos(phi0), r * np.sin(phi0), h0)

        L_AC = A.distance(C)
        L_BC = B.distance(C)
        
        return cls.from_L(L_AC, L_BC, n, r, m=m, c=c, e_p=e_p, name=name) 


    # representation de l'objet en chaine de caracteres
    def __str__(self):
        return f"{self.name} : n={self.n}, l={self.l_0}, b={self.b_0}, r={self.r}, h1={self.h1}, h2={self.h2}, m={self.m}"
    

    def __repr__(self):
        return self.__str__()

    def copy(self):
        return KOrigami(self.n, self.l_0, self.b_0, self.r, self.h1, self.h2, self.m, self.c, self.e_p, self.name + "_copy", self.color, self.inversed, self.stiffness_params)

    def set_stiffness_params(self, k =1.0, k_f1=0.0, k_f3=0.0, J_1=0.0, J_2=0.0, J_3=0.0, J_crit=0.0, theta_crit=0.0, k_crit=1.0, normalize=False):
        if normalize:
            k_f1=k_f1 / k
            k_f3=k_f3 / k
            J_1=J_1 / k
            J_2=J_2 / k
            J_3=J_3 / k
            J_crit=J_crit / k
            k = 1.0
        
        self.stiffness_params = {
            "k" : k,
            "k_f1" : k_f1,
            "k_f3" : k_f3,
            "J_1" : J_1,
            "J_2" : J_2,
            "J_3" : J_3,
            "J_crit" : J_crit,
            "theta_crit" : theta_crit,
            "k_crit" : k_crit
        }

    def set_stiffness_params_dict(self, stiffness_params, normalize = False):
            
            keys = ["k", "k_f1", "k_f3", "J_1", "J_2", "J_3", "J_crit", "theta_crit", "k_crit"]

            k = stiffness_params["k"] if "k" in stiffness_params else 1.0

            for key in keys :
                if key in stiffness_params :
                    if normalize and not key == "theta_crit":
                        stiffness_params[key] = stiffness_params[key] / k
                else :
                    if key in ["k", "k_crit"]:
                        stiffness_params[key] = 1.0
                    else :
                        stiffness_params[key] = 0.0
            
            self.stiffness_params = stiffness_params


    def stiffness_params_as_list(self):
        """
        Return the stiffness parameters of the Kresling tower as a list. The parameters are ordered as follows: k, k_f1, k_f3, J_1, J_2, J_3, J_crit, theta_crit, k_crit.
        """
        return [self.stiffness_params["k"], self.stiffness_params["k_f1"], self.stiffness_params["k_f3"], self.stiffness_params["J_1"], self.stiffness_params["J_2"], self.stiffness_params["J_3"], self.stiffness_params["J_crit"], self.stiffness_params["theta_crit"], self.stiffness_params["k_crit"]]

    def stiffness_params_as_csv(self):
        """
        Return the stiffness parameters of the Kresling tower as a CSV string. The parameters are ordered as follows: k, k_f1, k_f3, J_1, J_2, J_3, J_crit, theta_crit, k_crit.
        """
        s = ""
        for p in self.stiffness_params_as_list():
            s += str(p) + ","

        return s[:-1] + "\n" 

    def calculate_stable_heights(self, starts : None | list[Number] = None):
        """
        Search for the stable heights of the Kresling tower by minimizing the potential energy U. This method uses numerical optimization to find the heights that correspond to the minimum energy configurations of the tower. The stable heights are stored in the attributes h1 and h2.
        """
        if starts is None:
            if self.h1_an == self.h2_an:
                starts = [4*self.e_p, self.h2_an]
            else: 
                starts = [self.h1_an, self.h2_an]
    
        h1_res = root_scalar(self.dU_h, x0=self.h1_an)
        h2_res = root_scalar(self.dU_h, x0=self.h2_an)

        if not h1_res.converged and not h2_res.converged:
            print("Could not find stable heights for the Kresling tower. Please check the parameters of the tower.", self.name, "h1_an =", self.h1_an, "h2_an =", self.h2_an)
            # raise ValueError("Could not find stable heights for the Kresling tower. Please check the parameters of the tower.")

        h1 = h1_res.root if h1_res.converged else h2_res.root
        h2 = h2_res.root if h2_res.converged else h1_res.root

        if abs(h2 - h1) < h2 * 1e-3:
            h1 = h2
    
        self.h1 = h1
        self.h2 = h2

        if self.h1 > self.h2:
            self.h1, self.h2 = self.h2, self.h1
        # print("Stable heights found: h1 =", h1, self.h1, "h2 =", h2, self.h2)

    def nb_stable(self):
        """
        Calculate the number of stable positions for the Kresling tower.
        """

        if self.h1 == self.h2:
            return 1
        else:
            return 2

    def get_stable(self, index, analytic = False):
        if index == 0:
            return Point(self.phi(self.h1) * self.c, self.h1) if not analytic else Point(self.phi_1 * self.c, self.h1_an)
        return Point(self.phi(self.h2) * self.c, self.h2) if not analytic else Point(self.phi_2 * self.c, self.h2_an)


    # calcul de phi_l et phi_b (equations perso)
    def phi_l(self, h):
        return np.arccos((h**2 - self.l_0**2 + self.r**2 *(self.m**2 + 1))/(2*self.m*self.r**2)) - np.pi/self.n
    
    def phi_b(self, h):
        a = (h**2 - self.b_0**2 + self.r**2 *(self.m**2 + 1))/(2*self.m*self.r**2)
        if a < -1 or a > 1:
            # if self.verbose :
                # print("No solution for phi_b, returning 0 or pi for h =", h, self.name, "h1 =", self.h1, "h2 =", self.h2)
            if a < -1:
                return 0
            else:
                return np.pi
        return np.arccos(a) + np.pi/self.n

    # calcul de phi (equation perso)
    def phi_an(self, h) -> float:
        """
        Calculate the angle phi for a given height h using analytical expressions.
        """
        if self.h1 <= h and self.h2 >= h:
            return self.phi_l(h)
        else:
            return self.phi_b(h)

    def phi(self, h):
        """
        Calculate the angle phi for a given height h by minimizing the potential energy U. This method uses numerical optimization to find the angle that corresponds to the minimum energy configuration of the Kresling tower at the specified height.
        """
        return minimize_scalar(lambda phi : self.U(Point(phi, h)), bounds=((0, self.max_phi) if BOUNDED_PHI else (0, 2* np.pi))).x # type: ignore Limited phi to the range [0, max_phi] to ensure valid angles for the Kresling tower.


    def h_an(self, phi):
        """
        Calculate the height h for a given angle phi using analytical expressions. This method uses the geometric relationships of the Kresling tower to determine the height corresponding to the specified angle.
        """
        gamma = np.pi / self.n
        if phi <= self.phi_1 and phi >= self.phi_2:
            return np.sqrt(self.l_0**2 - self.r**2*(self.m**2 + 1 - 2 * self.m * np.cos(phi + gamma)))
        A = self.b_0**2 - self.r**2*(self.m**2 + 1 - 2 * self.m * np.cos(- phi + gamma))
        if A < 0:
            # print("No solution for h, returning max or min height for phi =", rad2deg(phi))
            if phi < self.phi_2:
                return 0
            else:
                return self.max_h
        return np.sqrt(A)

    def h(self, phi):
        """
        Calculate the height h for a given angle phi by minimizing the potential energy U. This method uses numerical optimization to find the height that corresponds to the minimum energy configuration of the Kresling tower at the specified angle.
        """
        return minimize_scalar(lambda h : self.U(Point(phi, h)), self.h_an(phi), bounds=(0, self.max_h)).x #type: ignore


    # parametres des tours fabriquees par J. Berre
    @staticmethod
    def tours_john(i : int) : 
        tours = [KOrigami(8, 202.2, 174.6, 90, 106.3, 166.3), 
                KOrigami(8, 174.2, 139.1, 90, 41.5, 124.7),
                KOrigami(8, 183.5, 148.5, 90, 80.0, 130.0),
                KOrigami(12, 210.2, 186.5, 100, 106.3, 166.3)]
        return tours[i]


    def as_dict(self):
        """
        Return a dictionary representation of the Kresling tower's parameters. 
        """
        return {
            "n": self.n,
            "l_0": self.l_0,
            "b_0": self.b_0,
            "r": self.r,
            "h1": self.h1,
            "h2": self.h2,
            "m": self.m,
            "color": self.color,
            "inversed": self.inversed,
            "c": self.c,
            "e_p": self.e_p,
            "stiffness_params": self.stiffness_params
        }


    def save(self, path = "", overwrite = False):
        """
        Save the Kresling tower's parameters to a json file. If the file does not exist, it will be created. If the tower's name already exists in the file and overwrite is set to False, the tower will not be saved and a message will be printed.

        Parameters
        ----------
        path : str, optional
            Path to the json file where the tower will be saved. If not provided, the default path is used (default is "").
        overwrite : bool, optional
            If True, the tower will overwrite any existing tower with the same name in the file. If False, the tower will not be saved if a tower with the same name already exists (default is False).

        Raises
        ------
        FileNotFoundError
            If the specified path does not exist.
        ValueError
            If the specified path is not a json file.

        """
        if path == "":
            path = ORIGAMI_DIR_PATH + "saved_towers.json"
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({}, f)
            print(f"{path} does not exist, creating it")
            # raise FileNotFoundError(f"Le path {path} n'existe pas")
        if not path.endswith(".json"):
            raise ValueError(f"{path} isn't a Json file")

        with open(path, "r") as f:
            towers = json.load(f)
            if self.name in towers.keys() and not overwrite:
                print("Name already exists, use overwrite=True to overwrite it")
                return None
        
        towers[self.name] = self.as_dict()

        with open(path, "w") as f:
            json.dump(towers, f, indent=4)
        print(f"{self.name} saved at {path}")

    @staticmethod
    def load(name, path = ""):
        """
        Load a Kresling tower from a json file

        Parameters
        ----------
        name : str
            Name of the tower to load
        path : str, optional
            Path to the json file where the tower is saved. If not provided, the default path is used (default is "").

        Returns
        -------
        KOrigami
            Kresling tower with the given name
            
        """
        if path == "":
            path = ORIGAMI_DIR_PATH + "saved_towers.json"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Path {path} does not exist")
        if not path.endswith(".json"):
            raise ValueError(f"Path {path} isn't a json file")
        
        with open(path, "r") as f:
            towers = json.load(f)
            if name not in towers.keys():
                raise NameError("Tower does not exist")
            return KOrigami.from_dict(towers[name], name)
    
    @staticmethod
    def names(path = ""):
        """
        Get the names of the saved towers in the file path
        
        Parameters
        ----------
        path : str, optional
            Path to the json file where the towers are saved. If not provided, the default path is used (default is "").

        Returns
        -------
        list
            List of names of the saved towers

        Raises
        ------
        FileNotFoundError
            If the specified path does not exist.
        ValueError
            If the specified path is not a json file.

        """
        if path == "":
            path = ORIGAMI_DIR_PATH + "saved_towers.json"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Le path {path} n'existe pas")
        if not path.endswith(".json"):
            raise ValueError(f"Le path {path} n'est pas un fichier txt")
        
        with open(path, "r") as f:
            towers = json.load(f)
            return towers.keys()


    def area(self):
        """
        Calculate the area of the Kresling towers panels.

        Returns
        -------
        str
            A string representation of the area calculation, showing the formula and the computed area in mm².

        """
        if self.m == 1:
            l = self.a * (self.n - 1) + np.sqrt(self.l_0**2 - self.r_p**2) 
            return f"{self.r_p} * {l} = {self.r_p * l} mm²"

        a1 = area_triangle(self.l_0, self.a, self.b_0)
        a2 = area_triangle(self.l_0, self.a * self.m, self.b_0)
        return f"{self.n} * {a1} + {a2} = {self.n * (a1 + a2)} mm²"


    
    # ------------- calcul des angles des plis montagnes, vallees et rho et des longueurs instantanées des plis -------------- 

    def dphi_num(self, h):
        """
        Calculate numerically the derivative of phi with respect to h using finite differences. 

        Parameters
        ----------
        h : float
            The height at which to compute the derivative of phi.

        Returns
        -------
        float
            The numerical derivative of phi with respect to h at the specified height.
        """
        return deriv_fun(lambda h : self.phi(h), deps=1e-5)(h)
    
    def d2phi_num(self, h):
        """
        Calculate numerically the second derivative of phi with respect to h using finite differences.

        Parameters
        ----------
        h : float
            The height at which to compute the second derivative of phi.
        
        Returns
        -------
        float
            The numerical second derivative of phi with respect to h at the specified height.
        """
        return deriv_fun(lambda h : self.dphi_num(h), deps=1e-5)(h)


    # =============== l =============== 
    def l(self, phi, h):
        """
        Calculate the length of the valley fold (l) for a given angle phi and height h
        
        Parameters
        ----------
        phi : float
            The angle of the tower
        h : float
            The height of the tower
        
        Returns
        -------
        float
            The length of the valley fold (l) for the given angle phi and height h
        
        """
        gamma = np.pi / self.n
        return np.sqrt(self.r**2 * (self.m**2 + 1 - 2*self.m*np.cos(gamma + phi)) + h**2)

    def dl_h(self, phi, dphi, h):
        """
        Calculate the derivative of the length of the valley fold (l) with respect to height (h) for a given angle phi and height h

        Parameters
        ----------
        phi : float
            The angle of the tower
        dphi : float
            The derivative of the angle of the tower with respect to height
        h : float
            The height of the tower

        Returns
        -------
        float
            The derivative of the length of the valley fold (l) with respect to height (h) for the given angle phi and height h
        """
        gamma = np.pi / self.n
        return (dphi * self.r**2 * self.m * np.sin(gamma + phi)+ h) / (self.l(phi, h))


    def d2_l_h2(self, phi, dphi, d2phi, h):
        """
        Calculate the second derivative of the length of the valley fold (l) with respect to height (h) for a given angle phi, its first derivative dphi, its second derivative d2phi, and height h

        Parameters
        ----------
        phi : float
            The angle of the tower
        dphi : float
            The first derivative of the angle of the tower with respect to height
        d2phi : float
            The second derivative of the angle of the tower with respect to height
        h : float
            The height of the tower

        Returns
        -------
        float
            The second derivative of the length of the valley fold (l) with respect to height (h) for the given angle phi, its first derivative dphi, its second derivative d2phi, and height h
        """
        gamma = np.pi / self.n
        a = self.r**2 * (self.m**2 + 1 - 2*self.m*np.cos(gamma + phi))
        da = 2 * self.m * self.r**2 * np.sin(gamma + phi) * dphi
        d2a = 2 * self.m * self.r **2 * (d2phi * np.sin(gamma + phi) + dphi ** 2 * np.cos(gamma + phi))
        # return a / (a + h**2)**(3/2)
        return (2* (a + h**2) * (d2a + 2) - (da + 2 * h) ** 2) / (2 * (a + h**2)**(3/2))
    
    def dl_phi(self, phi, h):
        """
        Calculate the derivative of the length of the valley fold (l) with respect to angle (phi) for a given angle phi and height h
        
        Parameters
        ----------
        phi : float
            The angle of the tower
        h : float
            The height of the tower
        
        Returns
        -------
        float
            The derivative of the length of the valley fold (l) with respect to angle (phi) for the given angle phi and height h
        """
        gamma = np.pi / self.n
        return self.r**2 * self.m * np.sin(gamma + phi) / self.l(phi, h)

    # =============== b =============== 
    
    def b(self, phi, h):
        """
        Calculate the length of the mountain fold (b) for a given angle phi and height h

        Parameters
        ----------
        phi : float
            The angle of the tower
        h : float
            The height of the tower

        Returns
        -------
        float
            The length of the mountain fold (b) for the given angle phi and height h
        """
        gamma = np.pi / self.n
        return np.sqrt(self.r**2 * (self.m**2 + 1 - 2*self.m*np.cos(gamma - phi)) + h**2)

    def db_h(self, phi, dphi, h):

        gamma = np.pi / self.n
        return (-dphi * self.r**2 * self.m * np.sin(gamma - phi)+ h) / (self.b(phi, h))
    
    
    def d2_b_h2(self, phi, h):
        gamma = np.pi / self.n
        a = self.r**2 * (self.m**2 + 1 - 2*self.m*np.cos(gamma - phi))
        return a / (a + h**2)**(3/2)

    def db_phi(self, phi, h):
        gamma = np.pi / self.n
        return - self.r**2 * self.m * np.sin(gamma - phi) / self.b(phi, h)

    # =============== theta_a =============== 
    
    def theta_a(self, phi, h):
        """ Angle entre base et panneau ABC"""
        gamma = np.pi/self.n

        rcos = self.r * (self.m * np.cos(phi)-np.cos(gamma))
        return np.arccos(-rcos/(np.sqrt(h**2 + rcos**2)))
    
    def dtheta_a_h(self, phi, dphi, h):

        gamma = np.pi/self.n
        dta = self.r*(-h*self.m*np.sin(phi)*dphi - self.m*np.cos(phi) + np.cos(gamma))/((h**2 + self.m**2*self.r**2*np.cos(phi)**2 - 2*self.m*self.r**2*np.cos(gamma)*np.cos(phi) + self.r**2*np.cos(gamma)**2)**(3/2)*np.sqrt(1/(h**2 + self.m**2*self.r**2*np.cos(phi)**2 - 2*self.m*self.r**2*np.cos(gamma)*np.cos(phi) + self.r**2*np.cos(gamma)**2)))
        return dta


    def d2_theta_a_h2(self, phi, h):
        gamma = np.pi/self.n
        rcospg = self.r * (self.m * np.cos(phi)-np.cos(gamma))
        return 2 * h * rcospg / (h**2 + rcospg**2)**2

    def dtheta_a_phi(self, phi, h):
        gamma = np.pi/self.n
        rcos = self.r * (self.m * np.cos(gamma) - np.cos(phi))
        return h * self.r * self.m * np.sin(phi) / (h **2 + rcos**2)

    # =============== theta_ah =============== 



    def theta_ah(self, phi, h):
        """ Angle entre haut et panneau BCD"""
        gamma = np.pi/self.n

        rcos = self.r * (self.m * np.cos(gamma)-np.cos(phi))
        return np.arccos(rcos/(np.sqrt(h**2 + rcos**2)))
    
    def dtheta_ah_h(self, phi, dphi, h):
        gamma = np.pi/self.n
        dtah = self.r*(-h*np.sin(phi)*dphi + self.m*np.cos(gamma) - np.cos(phi))/((h**2 + self.r**2*(self.m*np.cos(gamma) - np.cos(phi))**2)**(3/2)*np.sqrt(1/(h**2 + self.r**2*(self.m*np.cos(gamma) - np.cos(phi))**2)))
        return dtah
        return deriv_fun(lambda h : self.theta_ah(phi, h))(h)
        rcosgp = self.r * (self.m * np.cos(gamma)-np.cos(phi))
        return rcosgp / (h**2 + rcosgp**2)

    def d2_theta_ah_h2(self, phi, h):
        gamma = np.pi/self.n
        rcospg = self.r * (self.m * np.cos(gamma)-np.cos(phi))
        return - 2 * h * rcospg / (h**2 + rcospg**2)**2


    def dtheta_ah_phi(self, phi, h):
        gamma = np.pi/self.n
        rcos = self.r * (self.m * np.cos(gamma) - np.cos(phi))
        return h * self.r * np.sin(phi) / (h **2 + rcos**2)


    # =============== theta_b =============== 

    def theta_b(self, phi, h):
        """Angle montagne """
        gamma = np.pi/self.n
        rmgamma = self.r * (self.m * np.cos(gamma)-np.cos(phi))
        rmphi = self.r * (self.m * np.cos(phi)-np.cos(gamma))
        h2 = h**2
        A = -(h2*np.cos(phi + gamma) + rmgamma * rmphi)/(np.sqrt((h2 + rmgamma**2)*(h2 + rmphi**2)))
        # if A < -1 or A > 1:
        #     print("No solution for theta_b, returning 0 or pi for phi =", rad2deg(phi), "and h =", h, self.name, "h1 =", self.h1, "h2 =", self.h2, "A =", A)
        #     if A < -1:
        #         return 0
        #     else:
        #         return np.pi
        return np.arccos(A) * np.sign(np.sin(phi + gamma))

    def dtheta_b_h(self, phi, dphi, h):

        gamma = np.pi/self.n
        cp = np.cos(phi)
        sp = np.sin(phi)
        cg = np.cos(gamma)
        r = self.r
        m = self.m

        dtb = ((-h**2*np.sin(phi + gamma)*dphi + 2*h*np.cos(phi + gamma) - m*r**2*(m*np.cos(gamma) - np.cos(phi))*np.sin(phi)*dphi + r**2*(m*np.cos(phi) - np.cos(gamma))*np.sin(phi)*dphi)/np.sqrt((h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)) + (h**2*np.cos(phi + gamma) + r**2*(m*np.cos(gamma) - np.cos(phi))*(m*np.cos(phi) - np.cos(gamma)))*(-(2*h + 2*r**2*(m*np.cos(gamma) - np.cos(phi))*np.sin(phi)*dphi)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)/2 - (2*h - 2*m*r**2*(m*np.cos(phi) - np.cos(gamma))*np.sin(phi)*dphi)*(h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)/2)/(np.sqrt((h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2))*(h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)))/np.sqrt(1 - (h**2*np.cos(phi + gamma) + r**2*(m*np.cos(gamma) - np.cos(phi))*(m*np.cos(phi) - np.cos(gamma)))**2/((h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)))

        # dtb = ((-h**2*np.sin(phi + gamma)*dphi + 2*h*np.cos(phi + gamma) - m*r**2*(m*cg - cp)*sp*dphi + r**2*(m*cp - cg)*sp*dphi)/np.sqrt((h**2 + r**2*(m*cg - cp)**2)*(h**2 + r**2*(m*cp - cg)**2)) + (h**2*np.cos(phi + gamma) + r**2*(m*cg - cp)*(m*cp - cg))*(-(2*h + 2*r**2*(m*cg - cp)*sp*dphi)*(h**2 + r**2*(m*cp - cg)**2)/2 - (2*h - 2*m*r**2*(m*cp - cg)*sp*dphi)*(h**2 + r**2*(m*cg - cp)**2)/2)/(np.sqrt((h**2 + r**2*(m*cg - cp)**2)*(h**2 + r**2*(m*cp - cg)**2))*(h**2 + r**2*(m*cg - cp)**2)*(h**2 + r**2*(m*cp - cg)**2)))/np.sqrt(1 - (h**2*np.cos(phi + gamma) + r**2*(m*cg - cp)*(m*cp - cg))**2/((h**2 + r**2*(m*cg - cp)**2)*(h**2 + r**2*(m*cp - cg)**2)))

        return dtb
        return deriv_fun(lambda h : self.theta_b(phi, h))(h)
        h2 = h**2
        r2 = r**2
        cpg = np.cos(phi + gamma)
        a1 = m * cg - cp
        a2 = m * cp - cg

        b1 = h2 * cpg + r2 * a1 * a2
        b1_deriv = 2 * h * cpg

        b21 = h2 + a1**2 * r2
        b22 = h2 + a2**2 * r2
        b2 = b22 * b21
        b2_deriv = 2 * h * (2 * h2 + r2 * (a1**2 + a2**2))

        denom = b2 - b1**2 
        denom = np.sqrt(denom) 

        deriv = (2 * b2 * b1_deriv - b1 * b2_deriv) / (2 * denom * b2 )
        
        return deriv

    def d2_theta_b_h2(self, phi, h):
        gamma = np.pi/self.n
        cp = np.cos(phi)
        cg = np.cos(gamma)
        r = self.r
        m = self.m
        h2 = h**2
        r2 = r**2
        cpg = np.cos(phi + gamma)
        a1 = m * cg - cp
        a2 = m * cp - cg

        b1 = h2 * cpg + r2 * a1 * a2
        b1_deriv = 2 * h * cpg
        b1_d2eriv = 2 * cpg

        b21 = h2 + a1**2 * r2
        b22 = h2 + a2**2 * r2
        b2 = b22 * b21
        b2_deriv = 2 * h * (2 * h2 + r2 * (a1**2 + a2**2))
        b2_d2eriv = 2 * (6 * h2 + r2 * (a1**2 + a2**2))

        C1 = 2 * b2 * b1_deriv - b1 * b2_deriv
        C1_deriv = 2 * b2 * b1_d2eriv + b2_deriv * b1_deriv - b1 * b2_d2eriv

        b2_b1_2 = b2 - b1**2
        C2 = 1/(2 * b2 * np.sqrt(b2_b1_2))
        C2_deriv = -(b2_deriv / b2 + 0.5 * (b2_deriv - 2 * b1 * b1_deriv) / b2_b1_2) * C2

        return C1_deriv * C2 + C1 * C2_deriv


    def dtheta_b_phi(self, phi, h):
        gamma = np.pi/self.n
        cp = np.cos(phi)
        sp = np.sin(phi)
        cg = np.cos(gamma)
        r = self.r
        m = self.m
        h2 = h**2
        r2 = r**2
        cpg = np.cos(phi + gamma)
        spg = np.sin(phi + gamma)
        a1 = m * cg - cp
        a2 = m * cp - cg

        denom = h2 ** 2 * spg ** 2 + r2 * h2 * ((cg ** 2 + cp**2) * (1 + m**2 + 2 * m * cpg) - cg * cp * (4 * m + 2 * cpg * (1 + m**2)))
        denom = np .sqrt(denom) 

        b1 = h2 * cpg + r2 * a1 * a2
        b1_deriv = - (h2 * cpg + r2 * sp * (2 * m * cp + (1 + m**2) * cg))

        b21 = h2 + a1**2 * r2
        b22 = h2 + a2**2 * r2
        b2 = b22 * b21
        b2_deriv = 2 * r2 * sp * (h2 * (a1 + m * (cg - cp)) + r2 * (a1**3 + a2**2 * m * (cg - cp)))

        return - (b1_deriv / np.sqrt(b2) - 0.5 * b1 * b2_deriv / (np.sqrt(b2)* b2)) / denom


    # =============== theta_l =============== 


    def theta_l(self, phi, h):
        """Angle valley """
        gamma = np.pi/self.n
        rmgamma = self.r * (self.m * np.cos(gamma)-np.cos(phi))
        rmphi = self.r * (self.m * np.cos(phi)-np.cos(gamma))
        h2 = h**2
        A = -(h2*np.cos(phi - gamma) + rmgamma * rmphi)/(np.sqrt((h2 + rmgamma**2)*(h2 + rmphi**2)))
        # if A < -1 or A > 1:
        #     print("No solution for theta_l, returning 0 or pi for phi =", rad2deg(phi), "and h =", h, self.name, "h1 =", self.h1, "h2 =", self.h2, "A =", A)
        #     if A < -1:
        #         return 0
        #     else:
        #         return np.pi
        return (np.arccos(A))

    def dtheta_l_h(self, phi, dphi, h):

        gamma = np.pi/self.n
        cp = np.cos(phi)
        sp = np.sin(phi)
        cg = np.cos(gamma)
        r = self.r
        m = self.m
        r2_mcg_cp = r**2*(m*cg - cp)
        r2_mcp_cg = r**2*(m*cp - cg)

        dtl = ((-h**2*np.sin(phi - gamma)*dphi + 2*h*np.cos(phi - gamma) - m*r**2*(m*cg - cp)*sp*dphi +r**2*(m*cp - cg)*sp*dphi)/np.sqrt((h**2 + r**2*(m*cg - cp)**2)*(h**2 +r**2*(m*cp - cg)**2)) + (h**2*np.cos(phi - gamma) + r**2*(m*cg - cp)*(m*cp - cg))*(-(2*h + 2*r**2*(m*cg - cp)*sp*dphi)*(h**2 +r**2*(m*cp - cg)**2)/2 - (2*h - 2*m*r**2*(m*cp - cg)*sp*dphi)*(h**2 + r**2*(m*cg - cp)**2)/2)/(np.sqrt((h**2 + r**2*(m*cg - cp)**2)*(h**2 +r**2*(m*cp - cg)**2))*(h**2 + r**2*(m*cg - cp)**2)*(h**2 +r**2*(m*cp - cg)**2)))/np.sqrt(1 - (h**2*np.cos(phi - gamma) + r**2*(m*cg - cp)*(m*cp - cg))**2/((h**2 + r**2*(m*cg - cp)**2)*(h**2 +r**2*(m*cp - cg)**2)))

        # dtl = ((-h**2*np.sin(phi - gamma)*dphi + 2*h*np.cos(phi - gamma) - m*r**2*(m*np.cos(gamma) - np.cos(phi))*np.sin(phi)*dphi + r**2*(m*np.cos(phi) - np.cos(gamma))*np.sin(phi)*dphi)/np.sqrt((h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)) + (h**2*np.cos(phi - gamma) + r**2*(m*np.cos(gamma) - np.cos(phi))*(m*np.cos(phi) - np.cos(gamma)))*(-(2*h + 2*r**2*(m*np.cos(gamma) - np.cos(phi))*np.sin(phi)*dphi)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)/2 - (2*h - 2*m*r**2*(m*np.cos(phi) - np.cos(gamma))*np.sin(phi)*dphi)*(h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)/2)/(np.sqrt((h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2))*(h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)))/np.sqrt(1 - (h**2*np.cos(phi - gamma) + r**2*(m*np.cos(gamma) - np.cos(phi))*(m*np.cos(phi) - np.cos(gamma)))**2/((h**2 + r**2*(m*np.cos(gamma) - np.cos(phi))**2)*(h**2 + r**2*(m*np.cos(phi) - np.cos(gamma))**2)))
        
        return dtl

        return deriv_fun(lambda h : self.theta_l(phi, h))(h)
        gamma = np.pi/self.n
        cp = np.cos(phi)
        cg = np.cos(gamma)
        r = self.r
        m = self.m
        h2 = h**2
        r2 = r**2
        cpg_neg = np.cos(phi - gamma)
        a1 = m * cg - cp
        a2 = m * cp - cg

        b1 = h2 * cpg_neg + r2 * a1 * a2
        b1_deriv = 2 * h * cpg_neg

        b21 = h2 + a1**2 * r2
        b22 = h2 + a2**2 * r2
        b2 = b22 * b21
        b2_deriv = 2 * h * (2 * h2 + r2 * (a1**2 + a2**2))

        denom = 1 - b1**2 / b2
        denom = np.sqrt(denom) 

        deriv = (2 * b2 * b1_deriv - b1 * b2_deriv) / (2 * denom * b2 * np.sqrt(b2))
        
        return deriv
    

    def d2_theta_l_h2(self, phi, h):
        gamma = np.pi/self.n
        cp = np.cos(phi)
        cg = np.cos(gamma)
        r = self.r
        m = self.m
        h2 = h**2
        r2 = r**2
        cpg = np.cos(phi - gamma)
        a1 = m * cg - cp
        a2 = m * cp - cg

        b1 = h2 * cpg + r2 * a1 * a2
        b1_deriv = 2 * h * cpg
        b1_d2eriv = 2 * cpg

        b21 = h2 + a1**2 * r2
        b22 = h2 + a2**2 * r2
        b2 = b22 * b21
        b2_deriv = 2 * h * (2 * h2 + r2 * (a1**2 + a2**2))
        b2_d2eriv = 2 * (6 * h2 + r2 * (a1**2 + a2**2))

        C1 = 2 * b2 * b1_deriv - b1 * b2_deriv
        C1_deriv = 2 * b2 * b1_d2eriv + b2_deriv * b1_deriv - b1 * b2_d2eriv

        b2_b1_2 = b2 - b1**2
        C2 = 1/(2 * b2 * np.sqrt(b2_b1_2))
        C2_deriv = -(b2_deriv / b2 + 0.5 * (b2_deriv - 2 * b1 * b1_deriv) / b2_b1_2) * C2

        return C1_deriv * C2 + C1 * C2_deriv




    #----------- Energy and forces --------------

    def U(self, pos) -> Number:
        U_t = self.U_raid[0](self.stiffness_params)
        U_c = self.U_raid[1](self.stiffness_params)

        phi, h = pos
        phi = abs(phi)

        l = self.l(phi, h)
        b = self.b(phi, h) 
        theta_a = self.theta_a(phi, h)
        theta_ah = self.theta_ah(phi, h)
        theta_b = self.theta_b(phi, h)
        theta_l = self.theta_l(phi, h)

        n = self.n

        height_energy =  np.where(h < self.e_p * 4, 0.5 * self.stiffness_params["k_crit"] * (self.e_p * 4 - h)**2,  0)

        U_tcomp = n * (U_c(l, self.l_0) + U_c(b, self.b_0)) 
        U_ttor = n * (U_t(theta_a, np.pi/2) * self.a + U_t(theta_ah, np.pi/2) * self.a * self.m + U_t(theta_b, np.pi) * self.b_0 + U_t(theta_l, np.pi) * self.l_0) 

        return U_tcomp + U_ttor + height_energy # type: ignore

    def U_h(self, h) -> tuple[Number, Number]:
        minimized = minimize_scalar(lambda phi : self.U(Point(phi, h)), bounds=((0, self.max_phi) if BOUNDED_PHI else (0, 2* np.pi)))
        return minimized.fun, minimized.x # type: ignore

    def U_phi(self, phi) -> tuple[Number, Number]:
        res = minimize_scalar(lambda h : self.U(Point(abs(phi), h)), bounds=(0, self.max_h)) # type: ignore
        return res.fun, res.x # type: ignore

    def dU_h(self, h):
        # if len(h.shape) > 0:
        #     return np.array([self.dU_h(h_i) for h_i in h])
        
        phi = self.phi(h)
        dphi = self.dphi_num(h)

        l = self.l(phi, h)
        dl_dh = self.dl_h(phi, dphi, h)
        b = self.b(phi, h)
        db_dh = self.db_h(phi,dphi, h)
        
        theta_a = self.theta_a(phi, h)
        dth_a_dh = self.dtheta_a_h(phi, dphi, h)
        
        theta_ah = self.theta_ah(phi, h)
        dth_ah_dh = self.dtheta_ah_h(phi, dphi, h)
        
        theta_b = self.theta_b(phi, h)
        dth_b_dh = self.dtheta_b_h(phi, dphi, h)
        
        theta_l = self.theta_l(phi, h)
        dth_l_dh = self.dtheta_l_h(phi, dphi, h)

        n = self.n
        dU_t = self.dU_raid[0](self.stiffness_params)
        dU_c = self.dU_raid[1](self.stiffness_params)

        dU_h = np.where(h < self.e_p, - self.stiffness_params["k_crit"] * (self.e_p - h), 0)

        return n * (dU_c(l, dl_dh, self.l_0) + dU_c(b, db_dh, self.b_0) + dU_t(theta_a, dth_a_dh, np.pi/2) * self.a + dU_t(theta_ah, dth_ah_dh, np.pi/2) * self.a * self.m + dU_t(theta_b, dth_b_dh, np.pi) * self.b_0 + dU_t(theta_l, dth_l_dh, np.pi) * self.l_0) + dU_h 


    def dU_phi(self, pos):
        phi, h = pos

        l = self.l(phi, h) 
        dl_dphi = self.dl_phi(phi, h)
        b = self.b(phi, h) 
        db_dphi = self.db_phi(phi, h)

        n = self.n
        dU_c = self.dU_raid[1](self.stiffness_params)

        return n * (dU_c(l, dl_dphi, self.l) / self.l + dU_c(b, db_dphi, self.b) / self.b) #type: ignore


    def d2_U_h2(self, phi, h):

        return deriv_fun(lambda h : self.dU_h(h), deps=1e-15)(h)

        # n = self.n
        # d2U_c = self.d2U_raid[1](self.stiffness_params)
        # d2U_t = self.d2U_raid[0](self.stiffness_params)
    
        # dphi = self.dphi_num(h)


        # dl = self.l(phi, h) - self.l_0
        # dl_dh = self.dl_h(phi, dphi, h)
        # dl_d2h2 = self.d2_l_h2(phi,dphi, 0, h)
        # d2U_l = d2U_c(dl, dl_dh, dl_d2h2, self.l_0)


        # db = self.b(phi, h) - self.b_0
        # db_dh = self.db_h(phi, dphi, h)
        # db_d2h2 = self.d2_b_h2(phi, h)
        # d2U_b = d2U_c(db, db_dh, db_d2h2, self.b_0)

        # dth_a = np.pi/2 - self.theta_a(phi, h)
        # dth_a_dh = self.dtheta_a_h(phi, dphi, h)
        # dth_a_d2h2 = self.d2_theta_a_h2(phi, h)
        # d2U_tha = d2U_t(dth_a, dth_a_dh, dth_a_d2h2, np.pi/2)

        # dth_ah = np.pi/2 - self.theta_ah(phi, h)
        # dth_ah_dh = self.dtheta_ah_h(phi,dphi, h)
        # dth_ah_d2h2 = self.d2_theta_ah_h2(phi, h)
        # d2U_thah = d2U_t(dth_ah, dth_ah_dh, dth_ah_d2h2, np.pi/2)

        # dth_b = np.pi - self.theta_b(phi, h)
        # dth_b_dh = self.dtheta_b_h(phi,dphi, h)
        # dth_b_d2h2 = self.d2_theta_b_h2(phi, h)
        # d2U_thb = d2U_t(dth_b, dth_b_dh, dth_b_d2h2, np.pi)

        # dth_l = np.pi - self.theta_l(phi, h)
        # dth_l_dh = self.dtheta_l_h(phi,dphi, h)
        # dth_l_d2h2 = self.d2_theta_l_h2(phi, h)
        # d2U_thl = d2U_t(dth_l, dth_l_dh, dth_l_d2h2, np.pi)

        # return n * (d2U_l / self.l + d2U_b / self.b - d2U_tha * self.a - d2U_thah * self.a * self.m - d2U_thb * self.b - d2U_thl * self.l)


    def max_energy_transition(self, range : None | tuple[float, float] = None) -> tuple[float, float]:  
        """ Calculate the maximum energy of the tower between the value defined in range or its two stable positions if no range given 
        
        Parameters
        ----------
        range : None or tuple[float, float], optional
            A tuple defining the range of heights to consider for finding the maximum energy. If None, the function will use the two stable positions of the tower. Default is None.

        Returns
        -------
        tuple[float, float]
            A tuple containing the height at which the maximum energy occurs and the corresponding maximum energy value.
        """

        if range is None:
            if self.nb_stable == 1:
                return self.h1, self.U_h(self.h1)[0]
            range = (self.h1, self.h2)
        res = minimize_scalar(lambda h : -self.U_h(h)[0], bounds=range)
        return res.x, -res.fun # type: ignore


    def find_curve(self, x_values, rotation = False, graph = False):
        """
        Calculate the rotation / height curve of the tower for a given set of x values (either height or rotation angle).

        Parameters
        ----------
        x_values : array-like
            An array of values for either height or rotation angle, depending on the 'rotation' parameter.
        rotation : bool, optional
            If True, the function will compute the curve based on rotation angles; if False, it will compute based on heights. Default is False.
        graph : bool, optional
            If True, the function will plot the resulting curve. Default is False.

        Returns
        -------
        curve : ndarray
            A 2D array where each row corresponds to a point on the curve, with the first column representing the rotation values and the second column representing the corresponding height values.
        """

        curve = []
        for x in x_values:
            if rotation :
                h = minimize_scalar(lambda h : self.U(Point(x, h)), self.h(x), bounds=(0, self.max_h)).x # type: ignore
                curve.append([x, h])
            else:
                phi = minimize_scalar(lambda phi : self.U(Point(phi, x)), self.phi(x), bounds=((0, self.max_phi) if BOUNDED_PHI else (0, 2* np.pi))).x # type: ignore
                curve.append([phi, x])

        curve = np.array(curve)
        if graph:
            plt.plot(curve[:, 0], curve[:, 1])
            plt.xlabel("phi (rad)" if not rotation else "h (mm)")
            plt.ylabel("h (mm)" if not rotation else "phi (rad)")
            plt.title(f"Deplacement curve for {self.name}")
            plt.grid()
            plt.show()

        return curve



    def show_graph(self, type : str, height_abscisse = True, y_limit = None, x_limit = None, show_stables = False, save=False, save_path = None):
        """
        Show a graph of the energy, force, stiffness, or kinematics curve of the tower.

        Parameters
        ----------
        type : str
            The type of curve to display. Options are "energy", "force", "stiffness", or "kinematics".
        height_abscisse : bool, optional
            If True, the x-axis will represent height; if False, it will represent rotation angle. Default is True.

        """
        y_label = ""
        if x_limit is None:
            x_limit = (self.min_h, self.max_h) if height_abscisse else ((0, self.max_phi) if BOUNDED_PHI else (0, np.pi))

        x_values = np.linspace(x_limit[0], x_limit[1], 100)

        curve = self.find_curve(x_values , rotation=not height_abscisse)
        
        if type == "energy":
            y_label = "U"
            plt.plot(x_values if height_abscisse else rad2deg(x_values), [self.U(Point(curve[i][0], curve[i][1])) for i in range(len(curve))]) # type: ignore
            plt.xlabel("phi (rad)" if not height_abscisse else "h (mm)")
            plt.title(f"Energy curve for {self.name}")
            if show_stables:
                plt.scatter([self.h1, self.h2], [self.U_h(self.h1)[0], self.U_h(self.h2)[0]], color='red', label='Stable Points')
                plt.legend()
        elif type == "force":
            y_label = "dU/dh" if height_abscisse else "dU/dphi"
            plt.plot(x_values if height_abscisse else rad2deg(x_values), [self.dU_h(curve[i, 1]) for i in range(len(curve))] if height_abscisse else [self.dU_phi(Point(curve[i][0], curve[i][1])) for i in range(len(curve))])
            plt.xlabel("phi (rad)" if not height_abscisse else "h (mm)")
            plt.title(f"Force curve for {self.name}")
        elif type == "stiffness":
            y_label = "d2U/dh2"

            plt.plot(x_values if height_abscisse else rad2deg(x_values), [self.d2_U_h2(curve[i, 0], curve[i, 1]) for i in range(len(curve))])
            plt.xlabel("phi (rad)" if not height_abscisse else "h (mm)")
            plt.title(f"Stiffness curve for {self.name}")
        elif type == "kinematics":
            y_label = "phi (rad)" if height_abscisse else "h (mm)"

            plt.plot(x_values if height_abscisse else rad2deg(x_values), curve[:, 0] if height_abscisse else curve[:, 1])
            plt.xlabel("h (mm)" if height_abscisse else "phi (rad)")
            plt.title(f"Kinematics curve for {self.name}")
        if y_limit is not None:
            plt.ylim(y_limit)
        plt.xlim(x_limit)
        plt.ylabel(y_label)
        plt.grid()
        if not save:
            plt.show()
        else :
            if save_path is None:
                save_path = OUTPUT_DIR_PATH + "/single_tower/curves/"
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            file_name = f"{self.name}_{type}_curve.svg"
            plt.savefig(save_path + file_name, format='svg')
            print(f"Curve saved as {save_path + file_name}")
            plt.close()


    ### =============== Creation du patron =============== ###


    def create_patron_simplified(self, param_list : ParamList | None = None, flap : str | Pattern = "none", base_flaps : str | list[Pattern] = "none") -> Pattern:
        """
            flap : "none" => no flap, "default" => default flap, Pattern => pattern of the flap to add on each extreme of the pattern
        """


        #----------------- Initialisations of the parameters ---------------- 
        
        if param_list is None:
            param_list = ParamList()

        #verify the presence of the parameters in the template list
        if not param_list.template.contain_list(["fold_cut"]): # type: ignore
            raise ValueError(f"Not all parameters of {["fold_cut"]} is in the template list {param_list.template.__str__()}")

        # initial margin for the pattern
        w_margin = 5
        h_margin = 5

        # -------------- Initialisation of the values for the creation of the folds --------------
        alpha = alkashi_angle(self.l_0, self.a, self.b_0) # angle betweenm valley fold and base a 
        beta = alkashi_angle(self.l_0, self.b_0, self.m * self.a) # angle between mountain fold and valley fold 
        rho = alkashi_angle(self.b_0, self.a, self.l_0) # angle between mountain fold and base a
        dec_ang = 0 # angle between base a and horizontal

        # Lists of the folds to create
        down_line = []
        up_line = []
        mountain_line = []
        valley_line = []

        # starting point
        A0 = Point(0, 0)
        D0 = A0 + Vec.from_angle(beta + alpha + dec_ang, self.b_0)
        B = A0
        C = Point(0, 0)

        # width anf height of the pattern
        width = 0
        height = 0

        # -------------- Creation of the folds --------------
        for i in range(self.n):

            # compute the points of the folds
            A = B
            B = A + Vec.from_angle(dec_ang, self.a)
            C = A + Vec.from_angle(alpha + dec_ang, self.l_0)
            D = A + Vec.from_angle(beta + alpha + dec_ang, self.b_0)

            # add the folds to the lists
            down_line.append(Line(A, B))
            up_line.append(Line(D, C))
            mountain_line.append(Line(A, D))
            valley_line.append(Line(A, C))

            #compute width and height
            width = max(width, B[0], C[0], D[0])
            height = max(height, B[1], C[1], D[1])

            # update the angle for the next iteration
            dec_ang = (np.pi - (alpha + beta + rho))*(i+1)
        
        mountain_line.append(Line(B, C))

        # ------------- Creation of the pattern --------------     


        # Create the patron with the given parameters
        self.patron = Pattern(self.name, param_list=param_list, origin=Point(0, 0))

        # add the folds to the patron
        self.patron.add_folds(down_line + up_line, "n", 0)
        self.patron.add_folds(mountain_line, "m", 0)
        self.patron.add_folds(valley_line, "v", 0)

        


        # ------------- Creation of the flaps --------------

        # ------------- Closing flaps --------------

        # if flap is "default", create a default flap with the same height as the fold where it's attached and a width of a/3, with a cut fold on the outside of the pattern
        if isinstance(flap, str) and flap == "default":
            flap = Pattern(param_list=param_list)
            w = self.a/3
            angle = deg2rad(20)
            flap.w_h(w, self.b)
            A_flap = Point(w, 0)
            B_flap = A_flap - Vec.from_angle(-angle, w)
            D_flap = A_flap + Vec(0, self.b_0/2)
            C_flap = D_flap - Vec.from_angle(angle, w)
            flap.add_shapes([Line(A_flap, B_flap), Line(B_flap, C_flap), Line(C_flap, D_flap)], outside=True, param="cut")

        if isinstance(flap, Pattern):
            w_margin += flap.width
            # add the flap on the left side
            flap_left = flap.copy()
            flap_left.translate(Vec(-flap_left.width, 0))
            flap_left.rotate(Vec(0, 1).angle(Vec.from_2points(A0, D0)), Point(0, 0))
            flap_left.translate(A0)
            self.patron += flap_left

            # add the flap on the right side
            flap_right = flap.copy()
            flap_right.translate(Vec(-flap_right.width, 0))
            flap_right.rotate(np.pi + Vec(0, 1).angle(Vec.from_2points(B, C)), Point(0, 0))
            flap_right.translate(C)
            self.patron += flap_right

        # TODO ------------- Base flaps --------------
        
        angle = (1 - 3 / (2 * self.n)) * np.pi

        # b_flap = base_flap_pattern(param_list, angle=angle, w=self.a * self.m)
        # t_flap = base_flap_pattern(param_list, angle=angle, w=self.a, inv=True)


        # ------------- Finish creation of the pattern --------------

        # update the size of the pattern
        self.patron.w_h(width + 10, height + 10)
        self.patron.origin = Point(w_margin, h_margin)

        return self.patron


    


    ## TODO : add m
    ## TODO : replace closing and closing_type by string to understand what they do   
    def create_patron(self, h : Number =0, attache : Pattern | None = None, param_list : ParamList | None = None, closing : int = 2, side : int = 0, closing_type : int = 1, outside_param="fold_cut") -> Pattern:
        """
        Create the patron of the Kresling tower
        :param h: height of the tower, if 0, use h1
        :param attache: Patron to attach to the tower, if None, no attachment. Must be the first one on the top left of the patron and be open on the down side
        :param laser_cut: ParamList object to use for the patron, if None, use the default list
        :param closing: number of the closing method
        :param side: 0 => no sides diff, 1 => side1, 2 => side2
        :param closing_type: 1 => closing at half pane; 2 => closigne at half 2 panes 
        :return: Patron object
        """

        # ---------------- Initialisations of the parameters ----------------

        # Set h for asymetric patrons (h is the height where there should be touching between adjacent panels)
        if h == 0: 
            h = self.h1

        # margin for attache depending on closing type
        w = 5 + self.a/2 if (closing == 2 and side == 1) else 5 + self.a if (closing == 2 and side == 2) else 5 

        # Create the patron with the given parameters
        self.patron = Pattern(self.name, param_list=param_list, origin=Point(w, 5))
        
        #verify the presence of the parameters in the template list
        if not self.patron.param_list.template.contain_list([outside_param, "fold_cut"]): # type: ignore
            raise ValueError(f"Not all parameters of {[outside_param, "fold_cut"]} is in the template list {self.patron.param_list.template.__str__()}")
        
        # if attache is given, prepare it's place on the patron
        if isinstance(attache, Pattern): 
            attache.origin = self.patron.origin.copy() 
            self.patron.origin[1] += attache.height


        # ---------------------- Calculate the placement of the folds ----------------------


        dec = np.sqrt(self.b_0 ** 2 - self.r_p ** 2)

        phi = self.phi(h)

        angle_v = self.theta_l(phi, h)
        angle_m = self.theta_b(phi, h)
        if np.isnan(angle_m) :
            angle_m = 0
        if np.isnan(angle_v) :
            angle_v = 0

        long = self.a * self.n
        phi_delta = alkashi_angle(self.l_0, self.b_0, self.a)
        phi1 = np.arcsin(self.r_p/self.l_0)
        phi2 = phi_delta + phi1


        b_lines = [Line.from_angle(Point(0, 0), phi2, self.b_0)]
        l_lines = [Line.from_angle(Point(0, 0), phi1, self.l_0)]

        depl = Vec(self.a, 0)

        for i in range(1, self.n):
            b_line = b_lines[-1].copy()
            b_lines.append(Line(b_line[0] + depl, b_line[1] + depl))

            l_line = l_lines[-1].copy()
            l_lines.append(Line(l_line[0] + depl, l_line[1] + depl))
        
        last_bline = b_lines[-1].copy()
        last_bline.translate(depl)
        b_lines.append(last_bline)

        self.patron.add_folds(b_lines[1:-1], "m", angle_m)
        self.patron.add_folds(l_lines, "v", angle_v)
        
        if closing == 2 and side == 1:
            p2 = b_lines[0][1].copy()
            A = Point(0,0)
            if attache is not None:
                A = Point(-self.a/2, -attache.height)
                half_attache = attache.cut_half()
                half_attache.translate(-depl)
                self.patron += half_attache
            limit_lines : list[Shape] = [] 
            if closing_type == 2:
                p2.translate(-depl/2)
                if attache is None:
                    limit_lines.append(Line.from_dir(p2, depl / 2))
                else:
                    half_attache = attache.cut_half(0)
                    half_attache.rotate(np.pi)
                    half_attache.translate(Vec(dec - self.a, self.r_p + attache.height))
                    limit_lines.append(Line.from_dir(p2, Vec(0, half_attache.height)))
                    self.patron.add_shapes([Line.from_dir(Point(0,0), Vec(-half_attache.width / 2, 0))], param="fold_cut")
                    self.patron += half_attache
            limit_lines.extend([Line(A, Point(- self.a/2, 0)), Line(Point(-self.a/2, 0), p2)])
            self.patron.add_shapes(limit_lines, outside=True, param=outside_param)
            self.patron.add_folds([b_lines[0]], "m", angle_m)
        else:
            if not (closing == 2 and side == 2 and closing_type == 1):
                self.patron.add_folds([b_lines[0]], "m", angle_m, outside=True, param=outside_param)
        
        if closing == 2 and side == 2:
            p1 = Point(self.a * (self.n - 1), 0)
            p2 = l_lines[-1][1].copy()
            
            if closing_type == 2:
                p2.translate(depl/2)
                p1.translate(depl)
                self.patron.add_folds([b_lines[-1]], "m", angle_m)

            else :
                l_line = l_lines[0].copy()
                self.patron.add_shapes([Line(l_line[0] - depl, l_line[1] - depl)], outside=True, param=outside_param)

            
            limit_lines : list[Shape] = [Line(p1 + depl / 2, p2)]
            if attache is not None:
                p3 = Point(self.a * (self.n - 1) + self.a / 2, -attache.height)
                half_attache = attache.cut_half(0)
                half_attache.translate(Vec((self. n - 1) * self.a, 0))
                if closing_type == 2:
                    half_attache.translate(depl)
                    p3.translate(depl)
                    half_attache2 = attache.cut_half()
                    half_attache2.rotate(np.pi)
                    half_attache2.translate(Vec(dec + self.a * self.n, self.r_p + attache.height))
                    self.patron += half_attache2
                    self.patron.add_shapes([Line.from_dir(p2, Vec(- half_attache2.width / 2, 0))], param="fold_cut")
                    limit_lines.append(Line.from_dir(p2, Vec(0, half_attache.height)))

                limit_lines.append(Line(p3, p1 + depl / 2))
                self.patron += half_attache
            else : 
                limit_lines.append(Line.from_dir(p1, depl / 2))
            self.patron.add_shapes(limit_lines, outside=True, param=outside_param)
            if closing_type != 2:
                self.patron.add_folds([b_lines[0]], "m", angle_m)
        else :
            self.patron.add_folds([b_lines[-1]], "m", angle_m, outside=True, param=outside_param)


        if attache is None:
            self.patron.add_shapes([Line(Point(0, 0), Point(long, 0))], outside=True, param=outside_param)
            self.patron.add_shapes([Line(Point(dec, self.r_p), Point(dec + long, self.r_p))], outside=True, param=outside_param)
        else:
            dual_attache = attache.copy()
            dual_attache.rotate(np.pi)
            dual_attache.translate(Vec(dec, self.r_p + attache.height))
            if closing == 2 and side == 2 and closing_type == 1:
                dual_attache.translate(Vec(self.a, 0))
                dual_attache += attache.copy()
                dual_attache.translate(Vec(-self.a, 0))
            else :
                dual_attache += attache.copy()

            rho = self.theta_a(phi, h)
            up_folds = []
            down_folds = []
            for i in range(self.n):
                self.patron += dual_attache.copy()
                dual_attache.translate(Vec(self.a, 0))
                up_folds.append(Line(Point(i * self.a, 0), Point((i + 1) * self.a, 0)))
                up_folds.append(Line(Point(dec + i * self.a, self.r_p), Point(dec + (i + 1) * self.a, self.r_p)))
            if closing == 2 and side == 2 and closing_type == 1:
                up_folds[-1] = Line(Point(-self.a, 0), Point(0, 0))
            self.patron.add_folds(up_folds, "m", rho + np.pi/2, duplicate=True, param="fold_horizontal")
            # self.patron.add_folds(down_folds, "v", rho + np.pi/2, duplicate=True, param="fold_horizontal")
            
                
        
        self.patron.w_h((self.n + 1) * self.a, self.r_p)
        return self.patron

    
    def show(self):
        if self.patron is None:
            self.create_patron()
        self.patron.show() # type: ignore

    ## TODO : add m for certains 
    def create_3D(self, h_rep : Number | None = None, phi_rep : Number | None = None, **options):
        """
        type :
            0 => les plis ne sont pas des bonnes longuers (utilisation de phi)
            1 => le panneau n'est pas déformé (utilisation de rho)
            2 => le panneau est déformé comme 1 (utilisation des plis vallés / montagnes) 
        fold_pc : pourcentage de pliage (pour le type 2)
        h_rep : hauteur de la tour représentée 
        h_constr : hauteur de la tour pour laquelle on calcule les plis 
        side : 0 => pas d'asymetrie, 1 => asymetrie montagne, 2 => asymetrie vallee
        ep_tot : epaisseur pour le calcul (e)
        """



        # ------ Value initialisation -----
        if h_rep is None:
            h_rep = self.h1

        default_options = {"type": 0, "fold_pc": 100, "ep": 0, "decal": 0, "ep_tot": 0, "side": 0, "h_constr": h_rep, "rotation": 0}
        for key in default_options: # set default values for missing options
            if key not in options or options[key] is None:
                options[key] = default_options[key]

        type = options["type"]
        fold_pc = options["fold_pc"]
        e_pp = options["ep"]
        decal = options["decal"]
        ep_tot = options["ep_tot"]
        side = options["side"]
        h_constr = options["h_constr"]
        rotation = options["rotation"]



        gamma = self.c * np.pi / self.n
        if phi_rep is None:
            phi = self.phi(h_rep)
        else:
            phi = phi_rep
        phi = self.c * phi

        r = self.r * self.m if self.inversed else self.r
        m = 1 / self.m if self.inversed else self.m 

        x0 = r * np.cos(gamma)

        # ----- Calculates vertices of firsts panels ABC and BCD  -----
        A = Point(x0, - r * np.sin(gamma), 0)
        B = Point(x0, r * np.sin(gamma), 0)
        if type == 1:
            rho = self.theta_a(phi_rep, h_rep)
            C = Point(x0 - self.r_p * np.cos(rho), self.a / 2 + np.sqrt(self.b_0 ** 2 - self.r_p **2), self.r_p * np.sin(rho))
        else :
            C = Point(r * np.cos(phi) * m, r * np.sin(phi) * m, h_rep) 
        if type == 2:
            D = C.copy()
            D.translate(self.m * Vec.from_2points(A, B))
            angle_m_pc = (np.pi - self.theta_b(phi_rep, h_rep)) * fold_pc / 100
            D.rotate(angle_m_pc, C, Vec.from_2points(B, C))
        else :
            D = C.rotate(2 * gamma, Point(0, 0, 0), Vec(0, 0, 1))

        # rotation matrix for starting position


        # Calculation with angles between panels
        if type == 2:
            verts = [Polygon([A,B,C]), Polygon([B,C,D])]
            angle_m_pc = (np.pi - self.theta_b(phi_rep, h_rep)) * fold_pc / 100
            angle_v_pc = (np.pi - self.theta_l(phi_rep, h_rep)) * fold_pc / 100

            # TODO !!
            for i in range(self.n - 1):
                # get panels and their norms
                n_poly_P = verts[-2].copy()
                n_poly_Q = verts[-1].copy()
                v_norm_P = n_poly_P.normal_vect()
                v_norm_Q = n_poly_Q.normal_vect()

                # get the middle point of the edge
                middle = Point.from_list(n_poly_P[1] + n_poly_P[0]) / 2 if i % 2 == 1 else Point.from_list(n_poly_P[1] + n_poly_P[2]) / 2

                n_poly_P.rotate(np.pi, middle, v_norm_P)
                direc = v_norm_P * (ep_tot - e_pp) / 2 if ep_tot != 0 else Vec(0, 0, 0) 
                if i % 2 == 0:
                    n_poly_P.rotate(-angle_m_pc, n_poly_P[2] - direc, n_poly_P[1] - n_poly_P[2])
                else:
                    n_poly_P.rotate(-angle_v_pc, n_poly_P[1] + direc, n_poly_P[1] - n_poly_P[0])

                verts.append(n_poly_P)
            if side != 0 and ep_tot != 0:
                angle_m = self.theta_b(phi_rep, h_rep)
                angle_v = self.theta_l(phi_rep, h_rep)
                # angle_rho = self.angle_pli_rho(h)
                d_mont = ep_tot / np.tan(angle_m/2) if side == 1 else 0
                d_val = ep_tot / np.tan(angle_v/2) if side == 2 else 0
                for i in range(len(verts)):
                    verts[i] = verts[i].offset([-d_val, -d_mont, 0])

        else :
            verts = []

            # if asymetrie, offset the panel to reduce it's size
            if side != 0 and ep_tot != 0:
                angle_m = self.theta_b(phi_rep, h_rep)
                angle_v = self.theta_l(phi_rep, h_rep)

                d_mont = ep_tot / np.tan(angle_m/2) if side == 1 else 0
                d_val = ep_tot / np.tan(angle_v/2) if side == 2 else 0
                pol = Polygon([A, B, C, A]).offset([-d_val, -d_mont, 0])
                A = pol[0]
                B = pol[1]
                C = pol[2]


            # transformation matrix
            mat_rot = np.array([[np.cos(2 * gamma), -np.sin(2 * gamma), 0, 0],
                                [np.sin(2 * gamma), np.cos(2 * gamma), 0, 0],
                                [0, 0, 1, 0], [0, 0, 0, 1]])
            # mat_up_rot = np.array([[np.cos(phi + gamma), np.sin(phi + gamma), 0, 0],
            #                     [np.sin(phi + gamma), -np.cos(phi + gamma), 0, 0],
            #                     [0, 0, -1, h_rep], [0, 0, 0, 1]])

            # U2 = A.copy().transform(mat_up_rot)
            # V2 = B.copy().transform(mat_up_rot)
            # W2 = C.copy().transform(mat_up_rot)

            B2 = B.copy()
            C2 = C.copy()

            verts.append(Polygon([A, B, C]))
            verts.append(Polygon([B2, C2, D]))

            for _ in range(self.n - 1):
                A = A.transform(mat_rot)
                B = B.transform(mat_rot)
                C = C.transform(mat_rot)
                verts.append(Polygon([A, B, C]))
                B2 = B2.transform(mat_rot)
                C2 = C2.transform(mat_rot)
                D = D.transform(mat_rot)
                verts.append(Polygon([B2, C2, D]))
            
        # if chiral:
        #     for pol in verts:
        #         pol = pol.mirror(Plane(Point(0, 0, 0), Vec(0, 1, 0)))
        if rotation != 0:
            for pol in verts:
                pol = pol.rotate(rotation, Point(0, 0, 0), Vec(0, 0, 1))

        

        return verts  


    def create_volume(self, h_rep : Number | None = None, phi_rep : Number | None = None, **options): 
                    #   constr_type : int =0, fold_pc : Number =100, ep : Number =0, decal : Number=0, ep_tot : Number =0, side : int =0, h_constr : Number | None = None, rotation : Number = 0):
        """
        option: 
            constr_type : int =0, fold_pc : Number =100, ep : Number =0, decal : Number=0, ep_tot : Number =0, side : int =0, h_constr : Number | None = None, rotation : Number = 0
        """

        if h_rep is None:
            h_rep = self.h1
        
        default_options = {"constr_type": 0, "fold_pc": 100, "ep": 0, "decal": 0, "ep_tot": 0, "side": 0, "h_constr": h_rep, "rotation": 0}

        for key in default_options: # set default values for missing options
            if key not in options or options[key] is None:
                options[key] = default_options[key]
        
        if phi_rep is None:
            phi_rep = self.phi(h_rep)

        # print(f"Creating volume with h_rep : {h_rep}, phi_rep : {phi_rep}, constr_type : {constr_type}, fold_pc : {fold_pc}, ep : {ep}, decal : {decal}, ep_tot : {ep_tot}, side : {side}, h_constr : {h_constr}, flat : {flat}, rotation : {rotation}, chiral : {chiral}")

        verts = self.create_3D(h_rep, phi_rep, **options)

        # Add thickness to the volume
        ep = options["ep"]
        decal = options["decal"]
        if ep == 0:
            volume = Volume(verts)
        else:
            volume = verts[0].copy().extrude(ep)
            if decal != 0:
                normal = verts[0].normal_vect()
                normal.z = 0
                volume.translate(normal * decal)
            for i in range(1, len(verts)):
                plaque_volume = verts[i].copy().extrude(ep)
                if decal != 0:
                    normal = verts[i].normal_vect()
                    normal.z = 0
                    plaque_volume.translate(normal * decal)
                volume = volume + plaque_volume
        return volume


    def show_3D(self, h : float | None = None, phi : Number | None = None, constr_type=0, fold_pc=100, ep=0.0, show_circles=False, recreate = True, camera_pos= [45, 0, 25], rotation : Number= 0, translation : Number = 0, ax = None, show = True, save=False, save_path=None):
        """
        type : 
            O => les plis ne sont pas des bonnes longuers (utilisation de phi)
            1 => le panneau n'est pas déformé (utilisation de rho)
            2 => le panneau est déformé comme 1 (utilisation des plis vallés / montagnes) 
            3 => l et b ne sont pas reliés au sommet V (TODO)

        fold_pc : pourcentage de pliage (pour le type 2)        
        """
        if h is None:
            h = self.h2

        if self.volume is None or recreate:
            self.volume = self.create_volume(h, phi, constr_type=constr_type, fold_pc=fold_pc, ep=ep, rotation=rotation)
        
        if translation != 0:
            self.volume.translate(Vec(0, 0, translation))

        volume_mesh = self.volume.mesh_3D()
        if ax is None:
            ax = plt.figure().add_subplot(111, projection='3d')
            scale = volume_mesh.points.flatten() # type: ignore
            ax.auto_scale_xyz(scale, scale, scale) # type: ignore

        poly = Poly3DCollection(volume_mesh.vectors, alpha=0.5) # type: ignore
        poly.set_edgecolor('0')
        poly.set_facecolor(self.color)
        
        # optionally show the circles of the top and bottom faces
        if fold_pc == 100 and show_circles:
            theta = np.linspace(0, 2 * np.pi, 50)
            x_d = np.cos(theta) * self.r
            y_d = np.sin(theta) * self.r 
            z_d = np.zeros_like(theta)
            ax.plot(x_d, y_d, z_d, label='Down circle')
            z_up = z_d + h
            x_up = x_d * self.m
            y_up = y_d * self.m
            ax.plot(x_up, y_up, z_up, label='Up circle')


        ax.add_collection3d(poly) # type: ignore
        ax.set_aspect('equal')

        ax.set_title(self.name)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z') # type: ignore
        ax.grid(False)

        ax.azim = camera_pos[0] # type: ignore
        ax.dist = camera_pos[1] # type: ignore
        ax.elev = camera_pos[2] # type: ignore

        if show:
            plt.show()
            if save:
                if save_path is None:
                    save_path = OUTPUT_DIR_PATH + f"saved_towers_svg/"
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                plt.savefig(save_path + "{self.name}_3D.svg", format='svg')
                print(f"Saved 3D view to {save_path + f'{self.name}_3D.svg'}")
        else :
            return ax
    
    def polygons_from_pos(self, pos):
        volume = self.create_volume(pos[1], pos[0])
        volume_mesh = volume.mesh_3D()
        return volume_mesh.vectors # type: ignore

    def show_movement(self, start : Number = 0, end : Number = 100, nb_pos : int = 50, rotation = False, camera_pos_3D = [45, 0, 25], save_gif = False, gif_path = ""):
        
        fig = plt.figure(figsize=(10, 12), dpi=100)

        ax_3D = fig.add_subplot(111, projection='3d')

        # set the camera pos
        camera_pos = camera_pos_3D
        ax_3D.azim = camera_pos[0] # type: ignore
        ax_3D.dist = camera_pos[1] # type: ignore
        ax_3D.elev = camera_pos[2] # type: ignore

        # Setting the Axes properties
        ax_3D.set_xlabel('X')
        ax_3D.set_ylabel('Y')
        ax_3D.set_zlabel('Z') # type: ignore
        
        ax_3D.set(xlim3d=(-self.r, self.r), xlabel='X')
        ax_3D.set(ylim3d=(-self.r, self.r), ylabel='Y')
        ax_3D.set(zlim3d=(0, self.max_h), zlabel='Z')
        ax_3D.set_xticks(np.linspace(-self.r, self.r, 5))
        ax_3D.set_yticks(np.linspace(-self.r, self.r, 5))
        ax_3D.set_aspect('equal')

        poly_collections = []

        path = np.linspace(start, end, nb_pos)

        pos_path = [(self.phi(h), h) for h in path] if not rotation else [(phi, self.h(phi)) for phi in path]

        def animate(frame):
            #  ======== 3D animation =========
            # Clear previous collections
            for poly in poly_collections:
                poly.remove()
            poly_collections.clear()
        
            # Get new polygon data for current frame
            current_pos = pos_path[frame]  # Assuming 0 for second parameter
            polygon_data = self.polygons_from_pos(current_pos)
        
            # Create and add new polygons
            
            poly = Poly3DCollection(polygon_data, alpha=0.5, linewidths=1, edgecolors='k')
            poly.set_edgecolor('0')
            poly.set_facecolor(self.color)
            ax_3D.add_collection3d(poly) # type: ignore
            poly_collections.append(poly)
            
            return poly_collections

        anim = FuncAnimation(fig, animate, frames=nb_pos, interval=100, blit=False)
        if save_gif:
            if gif_path == "":
                gif_path = ORIGAMI_DIR_PATH + f"saved_towers_svg/{self.name}_animation.gif"
            anim.save(gif_path, writer='pillow', fps=10)
            print(f"Saved animation to {gif_path}")
        else :
            plt.show()        



    def save_stl(self, path, name="", h=None, constr_type=0, fold_pc=100, ep=0.5, recreate = False, rotation : Number = 0):
        if h is None:
            h = self.h1
        if self.volume is None or recreate:
            self.volume = self.create_volume(h, constr_type=constr_type, fold_pc=fold_pc, ep=ep, rotation=rotation) 
        volume_mesh = self.volume.mesh_3D()
        if name == "":
            name = self.name
        volume_mesh.save(path + f"{name}.stl") # type: ignore
        print(f"Saved {self.name} to {path + f'{name}.stl'}")











