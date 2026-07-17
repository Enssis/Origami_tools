import numpy as np
import os
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch
from scipy.optimize import minimize, minimize_scalar 

from ..Geometry import Point, Vec
from ..Utils import min_search, rad2deg, min_search_grad, add_arrow_to_line2D, hex_to_hsv, hsv_to_hex
from .kresling import TDK
from .. import get_origami_dir
from ..Utils._types import Number


ORIGAMI_DIR_PATH = get_origami_dir()


## Class for the serie assembly of multiples Kresling towers
class TDKAssembly:

    ## ------- CREATION OF THE ASSEMBLY -------
    def __init__(self, towers : list[TDK], name : str =""):
        """
        chiralities : if the tower turn clockwise or anticlockwise
        inversed : if the tower is inversed (up and down are swapped for the 3D view)
        """

        self.towers = towers
        
        # nomination of the assembly
        if name =="":
            n = self.towers[0].n
            
            self.name =  "TDK_Assembly_" 
            self.name += "n" + (str(n) if all(tower.n == n for tower in towers) else "diff") + "_"
            for i, tower in enumerate(towers):
                self.name += f"h{int(tower.h1*100)/100}-{int(tower.h2*100)/100}_r{tower.r}"
                self.name += "C" if tower.chiral else "A"
                if i != len(towers) - 1:
                    self.name += "_"
        else :
            self.name = name 

        self.patron = None
        self.volumes = None

    # function to create a TDKAssembly from a dict, for json loading
    @staticmethod
    def from_dict(d):
        towers = [TDK.from_dict(tower_d) for tower_d in d["towers"]]
        return TDKAssembly(towers, d["name"])

    # function to copy a TDKAssembly
    def copy(self):
        towers = [tower.copy() for tower in self.towers]
        return TDKAssembly(towers, self.name + "_copy")

    # function to load a TDKAssembly from a json file, the json file must be a dict with the name of the assembly as key and the dict of the assembly as value
    @staticmethod
    def load(name, path = ""):
        if path == "":
            path = ORIGAMI_DIR_PATH + "saved_multi_towers.json"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Le path {path} n'existe pas")
        if not path.endswith(".json"):
            raise ValueError(f"Le path {path} n'est pas un fichier json")

        with open(path, "r") as f:
            towers = json.load(f)
            if name not in towers.keys():
                raise ValueError(f"Le nom {name} n'existe pas dans le fichier {path}")
            return TDKAssembly.from_dict(towers[name])

    # ------------------- INTERNAL FUNCTIONS -------------------

    # Representation functions
    def __str__(self) -> str:
        return f"TDKAssembly with {len(self.towers)} towers, name : {self.name}. \n Towers : \n" + "\n".join([str(tower) for tower in self.towers])
    
    def __repr__(self) -> str:
        return self.__str__()
    
    def __getitem__(self, key) -> TDK:
        return self.towers[key]
    
    # Function to convert the multi tower in a dict for json saving
    def as_dict(self):
        return {
            "name": self.name,
            "towers": [tower.as_dict() for tower in self.towers]
        }

    def as_csv(self, save = True, path = "", overwrite = False):
        if save:
            if path == "":
                path = ORIGAMI_DIR_PATH + "saved_multi_towers.csv"
            if not os.path.exists(path):
                raise FileNotFoundError(f"Le path {path} n'existe pas")
            if not path.endswith(".csv"):
                raise ValueError(f"Le path {path} n'est pas un fichier csv")

        # create the header of the csv file
        header = "index,l,b,r,n,m,h1,h2,k_c,k_t,c"

        # create the line of the csv file
        lines = ""
        for i, tower in enumerate(self.towers):
            lines += f"{i},{tower.l},{tower.b},{tower.r},{tower.n},{tower.m},{tower.h1},{tower.h2},{tower.k_comp},{tower.k_tor},{tower.chiral}\n"
    
        # write the csv file
        if os.path.exists(path) and not overwrite and save:
            with open(path, "w") as f:
                f.write(header)
                f.write(lines)
        else :
            print(header)
            print(lines)


    # save the assembly in a json file, the json file is a dict with the name of the assembly as key and the dict of the assembly as value
    def save(self, path = "", overwrite = False):
        if path == "":
            path = ORIGAMI_DIR_PATH + "saved_multi_towers.json"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Le path {path} n'existe pas")
        if not path.endswith(".json"):
            raise ValueError(f"Le path {path} n'est pas un fichier json")

        with open(path, "r") as f:
            towers = json.load(f)
            if self.name in towers.keys() and not overwrite:
                print("Le nom existe deja")
                return None
        
        towers[self.name] = self.as_dict()

        with open(path, "w") as f:
            json.dump(towers, f, indent=4)


    # -------------------- CREATION OF THE VOLUMES AND 3D REPRESENTATION --------------------


    def create_volumes(self, h_rep : list[Number] | None = None, phi_rep : list[Number] | None = None, constr_type : int =0, fold_pc : Number =100, ep : Number =0, decal : Number=0, ep_tot : Number =0, side : int =0, h_constr : Number | None = None, base_rotation : Number = 0):
        """
        h_rep : list of heights for the representation, if None, the height h2 of each tower is used
        """
        
        volumes = []
        if h_rep is not None and len(h_rep) != len(self.towers):
            raise ValueError("The number of heights must be equal to the number of towers or 1")

        rotation = base_rotation # rotation of the processed tower to have a continuity in the rotation for the 3D assembly    
        height = 0 # offset height for the actual tower, to have a continuity in the height for the 3D assembly

        for i, tower in enumerate(self.towers):
            if h_rep is None:
                h = tower.h2
            else:
                h = h_rep[i]
            if phi_rep is None or len(phi_rep) != len(self.towers):
                phi = tower.phi(h)
            else:
                phi = phi_rep[i]

            tower_volume = tower.create_volume(h, abs(phi), constr_type, fold_pc, ep, decal, ep_tot, side, h_constr, rotation)
            rotation += (abs(phi) + np.pi / tower.n) * (-1 if tower.chiral else 1)  # rotation of the next tower, to have a continuity in the rotation for the 3D assembly
            tower_volume.translate(Vec(0, 0, height))
            height += h
            volumes.append(tower_volume)

        self.volumes = volumes    
        return volumes
    
    def polygons_from_pos(self, pos):
        volumes = self.create_volumes(pos[1], pos[0])
        volumes_mesh = [volume.mesh_3D() for volume in volumes]
        return [volume_mesh.vectors for volume_mesh in volumes_mesh]

    def show_3D(self, h : list[Number] | None = None, phi : list[Number] | None = None, constr_type=0, fold_pc=100, ep=0, show_type=0, recreate = True, camera_pos= [45, 0, 25], base_rotation : Number = 0, height_repr = None, save_svg = False, save_path = "", save_name = ""):
        """
        type : 
            O => les plis ne sont pas des bonnes longuers (utilisation de phi)
            1 => le panneau n'est pas déformé (utilisation de rho)
            2 => le panneau est déformé comme 1 (utilisation des plis vallés / montagnes) 
            3 => l et b ne sont pas reliés au sommet V (TODO)

        fold_pc : pourcentage de pliage (pour le type 2)        
        """

        if self.volumes is None or recreate:
            self.volumes = self.create_volumes(h, phi, constr_type, fold_pc, ep, base_rotation=base_rotation) 
        volumes_mesh = [volume.mesh_3D() for volume in self.volumes]


        ax = plt.figure().add_subplot(111, projection='3d')
        polys = [Poly3DCollection(volume_mesh.vectors, alpha=0.5) for volume_mesh in volumes_mesh] # type: ignore
        
        # Auto scale to the mesh size
        scale = volumes_mesh[-1].points.flatten() # type: ignore
        ax.auto_scale_xyz(scale, scale, scale) # type: ignore
        # height rep, set z axis of the graph to it
        if height_repr is not None:
            ax.set_zlim(0, height_repr)
        else :
            if h is None:
                h = [tower.h2 for tower in self.towers]
            ax.set_zlim(0, sum(h))

        for i, poly in enumerate(polys):
            poly.set_edgecolor('0')
            poly.set_facecolor(self.towers[i].color)
            ax.add_collection3d(poly) # type: ignore
        ax.set_aspect('equal')

        ax.set_title(self.name)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z') # type: ignore

        ax.azim = camera_pos[0] # type: ignore
        ax.dist = camera_pos[1] # type: ignore
        ax.elev = camera_pos[2] # type: ignore

        if save_svg:
            if save_path == "":
                save_path = ORIGAMI_DIR_PATH + "saved_multi_towers_svg/"
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            if save_name == "":
                save_name = self.name
            plt.savefig(save_path + f"{save_name}.svg")
            print(f"Saved {save_name}.svg in {save_path}")

        plt.show()  



    def phis_config(self, pos : list[int]):
        """pos : list of booleans of size n, 1 for high position, 0 for low position"""
        if len(pos) != len(self.towers):
            raise ValueError("The number of positions must be equal to the number of towers")
        sens = np.array([-1.0 if tower.chiral else 1.0 for tower in self.towers])
        return [tower.phi_2 if pos[i] else tower.phi_1 for i, tower in enumerate(self.towers)] * sens

    def phis_full_extended(self):
        sens = np.array([-1.0 if tower.chiral else 1.0 for tower in self.towers])
        return [tower.phi_2 for tower in self.towers] * sens

    def phis_full_contracted(self):
        sens = np.array([-1.0 if tower.chiral else 1.0 for tower in self.towers])
        return [tower.phi_1 for tower in self.towers] * sens

    def min_phi_stable(self):
        phi = 0
        for i, tower in enumerate(self.towers):
            if tower.chiral:
                phi -= tower.phi_1
            else:
                phi += tower.phi_2  
        return phi
    
    def max_phi_stable(self):
        phi = 0
        for i, tower in enumerate(self.towers):
            if tower.chiral:
                phi -= tower.phi_2
            else:
                phi += tower.phi_1  
        return phi
    
    def max_height_stable(self):
        return sum([tower.h2 for tower in self.towers])

    def min_height_stable(self):
        return sum([tower.h1 if tower.nb_stable == 2 else tower.h2 for tower in self.towers])


    def U(self, phi : list[Number] |np.ndarray, h : list[Number] |np.ndarray):
        if len(phi) != len(self.towers) or len(h) != len(self.towers):
            raise ValueError("The number of towers must be equal to the number of phi, h")
        U_tot = 0
        for i in range(len(self.towers)):
            tower = self.towers[i]
            # print(f"phi[{i}] = {rad2deg(phi[i])}, h[{i}] = {h[i]}")
            U_tot += tower.U(abs(phi[i]), h[i])
        return U_tot

    def dU_dh(self, phi : list[Number], h : list[Number]):
        if len(phi) != len(self.towers) or len(h) != len(self.towers):
            raise ValueError("The number of towers must be equal to the number of phi, h")
        dU_dh_tot = 0
        for i in range(len(self.towers)):
            tower = self.towers[i]
            # dU_dh_tot += tower.deriv_U_h(phi[i], h[i])
            dU_dh_tot += tower.deriv_U_h(h[i])
        return dU_dh_tot
    

    
    def dU_dphi(self, phi : list[Number], h : list[Number]):
        if len(phi) != len(self.towers) or len(h) != len(self.towers):
            raise ValueError("The number of towers must be equal to the number of phi, h")
        dU_dphi_tot = 0
        for i in range(len(self.towers)):
            tower = self.towers[i]
            dU_dphi_tot += tower.deriv_U_phi(phi[i], h[i])
        return dU_dphi_tot

    
    def d2U_dh2(self, phi : list[Number], h : list[Number]):
        if len(phi) != len(self.towers) or len(h) != len(self.towers):
            raise ValueError("The number of towers must be equal to the number of phi, h")
        d2U_dh2_tot = 0
        for i in range(len(self.towers)):
            tower = self.towers[i]
            d2U_dh2_tot += tower.d2_U_h2(phi[i], h[i])
        return d2U_dh2_tot
    
    # TODO
    def d2U_dphi2(self, phi : list[Number], h : list[Number]):
        if len(phi) != len(self.towers) or len(h) != len(self.towers):
            raise ValueError("The number of towers must be equal to the number of phi, h")
        d2U_dh2_tot = 0
        for i in range(len(self.towers)):
            tower = self.towers[i]
            d2U_dh2_tot += 0
        return d2U_dh2_tot



    def U_simp_phi(self, phi_tot, x):
        # print(phi_tot, x)
        phi0 = abs(phi_tot - np.sum(x)) % (2*np.pi)
        # print("phi0 :", [phi0], "x :", x)
        phis = [phi0] 
        phis.extend(np.array(x))
        phis = [phi % (2 * np.pi) for phi in phis]
        # print("phis :", phis)
        hs = [tower.h(phi) for tower, phi in zip(self.towers, phis)]

        # print("phis :", phis, "hs :", hs)
        return self.U(phis, hs)
    
    def U_simp_h(self, h_tot, x):
        if len(x) == len(self.towers) -1:
            h0 = h_tot - np.sum(x)
            hs = [h0] 
            hs.extend(np.array(x))
        else :
            hs = x

        U_tot = 0

        # exponential param to avoid h <= 0 in the minimization
        # a = 0
        # b = 1
        # exp_val = a * np.exp(-b * h)
        # print("h0 :", [h0], "x :", x, len(x))
        # print("hs :", hs)
        # print(len(self.towers), len(hs))
        for i, h in enumerate(hs):
            U_tot += minimize_scalar(lambda phi : self.towers[i].U(phi, h), self.towers[i].phi(h), bounds=(0, 2 * np.pi)).fun # type: ignore
        return U_tot

    def U_constrained_h(self, phi_tot, h_tot, phi, h):
        if len(phi) != len(self.towers)-1 or len(h) != len(self.towers) -1:
            raise ValueError("The number of towers must be equal to the number of phi, h")

        phi_0 = abs(phi_tot - np.sum(phi)) % (2*np.pi)
        phi_full = [phi_0]
        phi_full.extend(phi)
        h_0 = h_tot - np.sum(h)
        h_full = [h_0]
        h_full.extend(h)
        # print("phi_full :", phi_full, "h_full :", h_full, "phi_tot :", phi_tot, "h_tot :", h_tot, "phi :", phi, "h :", h)
        # print(phi_0, h_0)
        return self.U(phi_full, h_full)

    def U_phi_tot(self, x, phi_tot):
        """"x : list of phi then h without the first phi which is deduced from phi_tot and the other phis"""
        hs = [h for h in x[len(self.towers)-1:]]
        phis = [phi if phi > 0 else -phi for phi in x[:len(self.towers)-1]]
        phis = [abs(phi_tot - np.sum(phis)) % (2*np.pi)] + phis
        return self.U(phis, hs)




    def show_tower_movement(self, x_ax : list[Number] | np.ndarray , curve : list[list[list[Number]]], limit_pts : list[Number] |list[int] | None = None, save=False, path="", name="", animated=True, rotation = True, camera_pos_3D = [45, 0, 5], height3Dgraph = 2, show_stability = False, show_arrows = False, hue=270, c_value=1, dpi=100, time=10, **organisation):
        """ 
            Show the graphs corresponding to the movement of the towers
    
            Parameters
            ----------
            x_ax : list[Number]
                list of the x axis values corresponding to the curve points, must be the same size as the number of points in the curve
            curve : list[list[Number]]
                list of the points of the curve, each point is a list of the phi and h of each tower, must be the same size as the number of points in x_ax

            organisation : dict
                dict of the graphs to show and their position in the figure, the keys are the graph types and the values are the position in the figure (col, row), if empty, only the energy graph is shown in a 1x1 figure
                possible graph types : 
                - assemb3D : the 3D representation of the assembly 
                - energy : the energy of the system as a function of the x axis
                - kinematic : the relation between the x axis and the other variable (if x axis is phi, the kinematic graph shows h as a function of phi, if x axis is h, the kinematic graph shows phi as a function of h)
                - force : the derivative of the energy with respect to the x axis (if x axis is phi, the force graph shows dU/dphi as a function of phi, if x axis is h, the force graph shows dU/dh as a function of h)
                - stiffness : the second derivative of the energy with respect to the x axis (if x axis is phi, the stiffness graph shows d2U/dphi2 as a function of phi, if x axis is h, the stiffness graph shows d2U/dh2 as a function of h)
                - angle : the angle of each tower as a function of the x axis
                - height : the height of each tower as a function of the x axis
                        
            Raises
            ------
            ValueError
                If the number of points in the curve is not equal to the number of points in the x axis
                If the number of points in the curve is not equal to the number of towers

            Example
            -------
            >>> 
            
        """

        if len(curve) != len(x_ax):
            raise ValueError("The number of points in the curve must be equal to the number of points in the x axis")
        if len(curve[0]) != 2 or len(curve[0][0]) != len(self.towers):
            raise ValueError("The number of points in the curve must be equal to the number of towers")

        if limit_pts is not None and len(limit_pts) == 2:
            limit_pts = None

        #  ------------ Placement gestion ----------------
        if organisation == {}:
            organisation = {"assemb3D" : (0, 0),  "energy" : (1, 0), "kinematic" : (1, 1), "angle" : (2, 0)}
        ncol = 0
        nrow = 0

        graphs = organisation.keys()
        
        # calculate the number of columns and rows needed for the figure
        for val in organisation.values() :
            if val[0] + 1 > ncol :
                ncol = val[0] + 1
            if val[1] + 1 > nrow :
                nrow = val[1] + 1 
            

        # -------------------- Values Initialisation ------------------- 
        # sens for the movement of the towers, if chiral, the movement is inverted
        sens = np.array([-1.0 if tower.chiral else 1.0 for tower in self.towers])

        # color values for the graphs, if limit_pts is not None, the color values are calculated to have a gradient between 0.6 and 1, otherwise, the color values are all equal to c_value
        if limit_pts is not None:
            color_values = [0.6 + 0.4 *i / (len(limit_pts) - 2) for i in range(len(limit_pts) - 1)]
        else :
            color_values = [c_value]

        # labels for the x axis, if rotation, the x axis is the total angle of the towers, otherwise, the x axis is the total height of the towers
        x_label = r"$\varphi_{total}$ (deg)" if rotation else r"$h_{total}$ (mm)"
        x_ax = rad2deg(np.array(x_ax)) if rotation else np.array(x_ax)

        # informations for the graphs, the function is the function to calculate the y values of the graph, if multi_line is True, the function returns a list of functions, one for each line of the graph, otherwise, the function returns a single function for the whole graph
        graph_infos = {
            "energy" : {"ylabel" : r"$U(\varphi)$" if rotation else r"$U(h)$", "title" : "Energy of the system", "function" : lambda x, y : self.U(x * sens, y), "multi_line" : False, "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], "arrows" : True},
            
            "kinematic" : {"ylabel" : r"$\varphi_{total}$ (deg)" if not rotation else r"$h_{total}$ (mm)", "title" : f"Relation {"$h(\\varphi)$" if rotation else "$\\varphi(h)$"} of the system", "function" : lambda x, y : sum(y) if rotation else rad2deg(sum(x)), "multi_line" : False, "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], "arrows" : True},

            "force" : {"ylabel" : r"$\frac{dU}{d\varphi}(\varphi)$" if rotation else r"$\frac{dU}{dh}(h)$", "title" : "Force of the system", "function" : lambda x, y : self.dU_dphi(x * sens, y) if rotation else self.dU_dh(x, y), "multi_line" : False, "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], "arrows" : True},

            "stiffness" : {"ylabel" : r"$\frac{d^2U}{dh^2}(\varphi, h_{num}(\varphi))$" if rotation else r"$\frac{d^2U}{dh^2}(h)$", "title" : "Stiffness of the system", "function" : lambda x, y : self.d2U_dphi2(x * sens, y) if rotation else self.d2U_dh2(x, y), "multi_line" : False, "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], "arrows" : True},

            "angle" : {"ylabel" : r"$\varphi$ (deg)", "title" : "Angle of the towers", "function" : [(lambda i : (lambda x, y : abs(rad2deg(x[i]))))(j) for j in range(len(self.towers))] , "multi_line" : True, "colors": [[hsv_to_hex(hex_to_hsv(tower.color)[0], 1, color_value) for color_value in color_values] for tower in self.towers], "arrows" : False},

            "height" : {"ylabel" : r"$h$ (mm)", "title" : "Height of the towers", "function" : [(lambda i : (lambda x, y : y[i]))(j) for j in range(len(self.towers))] , "multi_line" : True, "colors": [[hsv_to_hex(hex_to_hsv(tower.color)[0], 1, color_value) for color_value in color_values] for tower in self.towers], "arrows" : False},
        }

        # the graph with the 3D represtation of the assembly is treated separately
        assemb3D = "assemb3D" in graphs
        if assemb3D:
            graphs = [graph for graph in graphs if graph != "assemb3D"]

        points = {}

        # create the figure with the right size according to the number of graphs to show
        fig = plt.figure(figsize=(ncol * 5, min(nrow * 4, 12)), dpi=dpi)

        # calculate the stability points by finding the points where the force changes sign, they are shown on the graphs with a red cross
        stability_points = []
        if show_stability:
            force_fun = lambda x, y : self.dU_dphi(x * sens, y) if rotation else self.dU_dh(x, y)
            F_curve = [force_fun(curve[i][0], curve[i][1]) for i in range(len(x_ax))]
            previous_val = F_curve[0]
            for i in range(1, len(F_curve)):
                current_val = F_curve[i]
                [phi1, h1] = curve[i-1]
                [phi2, h2] = curve[i]
                phi1 = sum(phi1)
                h1 = sum(h1)
                phi2 = sum(phi2)
                h2 = sum(h2)
                val_change = (current_val - previous_val)
                h_change = h2 - h1
                if current_val * previous_val < 0 and current_val * h_change > previous_val * h_change:
                    print(f"current_val : {current_val}, previous_val : {previous_val}, val_change : {val_change}")
                    print(f"phi1 : {rad2deg(phi1)}, h1 : {h1}, phi2 : {rad2deg(phi2)}, h2 : {h2}, h_change : {h_change}")
                    # print(curve[i])
                    # h0 = h_change/val_change * (-previous_val) + h1
                    # phi0 = (phi2-phi1)/val_change * (-previous_val) + phi1
                    stability_points.append(curve[i])
                previous_val = current_val



        # -------------------- Graph with the 3D representation of the tower -------------------------
        if assemb3D:
            position = organisation["assemb3D"]
            ax_3D = plt.subplot2grid((nrow, ncol), position, rowspan=min(height3Dgraph, nrow), projection="3d")

            # set the camera pos
            camera_pos = camera_pos_3D
            ax_3D.azim = camera_pos[0] # type: ignore
            ax_3D.dist = camera_pos[1] # type: ignore
            ax_3D.elev = camera_pos[2] # type: ignore

            # Setting the Axes properties
            ax_3D.set_xlabel('X')
            ax_3D.set_ylabel('Y')
            ax_3D.set_zlabel('Z') # type: ignore
            
            ax_3D.set(xlim3d=(-self.towers[0].r, self.towers[0].r), xlabel='X')
            ax_3D.set(ylim3d=(-self.towers[0].r, self.towers[0].r), ylabel='Y')
            ax_3D.set(zlim3d=(0, self.max_height_stable() * 1.1), zlabel='Z')
            ax_3D.set_xticks(np.linspace(-self.towers[0].r, self.towers[0].r, 5))
            ax_3D.set_yticks(np.linspace(-self.towers[0].r, self.towers[0].r, 5))
            ax_3D.set_aspect('equal')

            legend_elements = [Patch(facecolor=self.towers[i].color, edgecolor=None, label=f'Tower {i+1}') for i in range(len(self.towers))]
            ax_3D.legend(handles=legend_elements, loc="upper left")

        # Store polygon collection references
        poly_collections = []

        # --------------------- Graphs --------------------------
        axes = {}
        y_lims = {}
        # Set the axes and their position in the window according to the organisation given in argument
        for graph in graphs:
            position = organisation[graph][:2]
            axes[graph] = fig.add_subplot(nrow, ncol , position[0] + 1 + ncol * position[1])
            if len(organisation[graph]) == 4:
                y_lims[graph] = organisation[graph][2:4]
            else :
                y_lims[graph] = None
            
        
        margin_pc = 0.05 # margin percentage for the y axis of the graphs, to avoid the curves to be too close to the limits of the graph
        # Plot the curves on the graphs, if segments are given, plot each segment with a different color and add a label with the value of phi or h for the segment
        if limit_pts is not None:
            ind_s = 0
            ind_s_prec = 0
            extremums = [[-np.inf, np.inf] for _ in range(len(graphs))]
            for i in range(len(limit_pts) - 1):
                ind_s_prec = ind_s
                x = [x_ax[ind_s]] 
                while x[-1] != limit_pts[i+1] :
                    ind_s += 1
                    x.append(x_ax[ind_s])

                x = rad2deg(np.array(x)) if rotation else np.array(x)

                label = f"$\\varphi$ from {str(int(rad2deg(limit_pts[i])))}° to {str(int(rad2deg(limit_pts[i+1])))}°" if rotation else f"$h$ from {str(int(limit_pts[i]*100)/100)} to {str(int(limit_pts[i + 1]*100)/100)}"

                for k, graph in enumerate(graphs):
                    if graph_infos[graph]["multi_line"]:
                        for j in range(len(self.towers)):
                            y = [graph_infos[graph]["function"][j](curve[ind_s_prec + i][0], curve[ind_s_prec + i][1]) for i in range(len(x))]
                            line = axes[graph].plot(x, y, color=graph_infos[graph]["colors"][j][i], label=label + f" - Tower {j+1}")
                            if max(y) > extremums[k][0]:
                                extremums[k][0] = max(y)
                            if min(y) < extremums[k][1]:
                                extremums[k][1] = min(y)
                            if graph_infos[graph]["arrows"] and show_arrows:
                                add_arrow_to_line2D(axes[graph], line, arrow_locs=np.linspace(0, 1, int(10 * (ind_s - ind_s_prec) / len(x_ax))), arrowsize=1.5)
                    else :
                        y = [graph_infos[graph]["function"](curve[ind_s_prec + j][0], curve[ind_s_prec + j][1]) for j in range(len(x))]
                        line = axes[graph].plot(x, y, color=graph_infos[graph]["colors"][i], label=label)
                        if max(y) > extremums[k][0]:
                            extremums[k][0] = max(y)
                        if min(y) < extremums[k][1]:
                            extremums[k][1] = min(y)
                        if graph_infos[graph]["arrows"] and show_arrows:
                            add_arrow_to_line2D(axes[graph], line, arrow_locs=np.linspace(0, 1, int(10 * (ind_s - ind_s_prec) / len(x_ax))), arrowsize=1.5)
                if i == len(limit_pts) - 2:
                    for k, graph in enumerate(graphs):
                        if y_lims[graph] is not None:
                            axes[graph].set_ylim(y_lims[graph][0], y_lims[graph][1])
                        else :
                            diff = (extremums[k][0] - extremums[k][1]) * margin_pc
                            axes[graph].set_ylim(extremums[k][1] - diff, extremums[k][0] + diff)
        else :
            for graph in graphs:
                if graph_infos[graph]["multi_line"]:
                        max_y = -np.inf
                        min_y = np.inf
                        for j in range(len(self.towers)):
                            y = [graph_infos[graph]["function"][j](curve[i][0] , curve[i][1]) for i in range(len(x_ax))]
                            line = axes[graph].plot(x_ax, y, color=graph_infos[graph]["colors"][j][0], label=f"Tower {j+1}")
                            if max(y) > max_y:
                                max_y = max(y)
                            if min(y) < min_y:
                                min_y = min(y)
                            if graph_infos[graph]["arrows"] and show_arrows:
                                add_arrow_to_line2D(axes[graph], line, arrow_locs=[0.11, 0.21, 0.31, 0.41, 0.61, 0.71, 0.81, 0.91], arrowsize=1.5)
                        diff = (max_y - min_y) * margin_pc
                else :
                    y = [graph_infos[graph]["function"](curve[i][0], curve[i][1]) for i in range(len(x_ax))]
                    line = axes[graph].plot(x_ax, y, color=graph_infos[graph]["colors"][0], label=graph)
                    max_y = max(y)
                    min_y = min(y)
                    diff = (max(y) - min(y)) * margin_pc
                    if graph_infos[graph]["arrows"] and show_arrows:
                        add_arrow_to_line2D(axes[graph], line, arrow_locs=[0.11, 0.21, 0.31, 0.41, 0.61, 0.71, 0.81, 0.91], arrowsize=1.5)
                if show_stability:
                    # print(f"stability points : {stability_points}, {stability_points[0][0]},{stability_points[0][1]}")
                    y = [graph_infos[graph]["function"](stability_points[i][0], stability_points[i][1]) for i in range(len(stability_points))]
                    x = [sum(stability_points[i][0] * sens) if rotation else sum(stability_points[i][1]) for i in range(len(stability_points))]
                    # print(f"stability points x : {x}, y : {y}")
                    axes[graph].plot(x, y, "kx", label="Stability points")

                if y_lims[graph] is not None:
                    axes[graph].set_ylim(y_lims[graph][0], y_lims[graph][1])
                else :
                    axes[graph].set_ylim(min_y - diff, max_y + diff)
        


        for graph in graphs:
            # Create the point that will follow the movement of the towers on the graph
            points[graph] = axes[graph].plot([], [], "ro", label="current position")[0]

            # add all the decoration around the graphs
            axes[graph].set_xlabel(x_label)
            axes[graph].set_ylabel(graph_infos[graph]["ylabel"])
            axes[graph].set_title(graph_infos[graph]["title"])
            axes[graph].grid()
            axes[graph].ticklabel_format(axis='y', style='sci', scilimits=(-1,1))
            # axes[graph].set_ylim(0, 1e-3) if graph == "energy" else None
            axes[graph].legend()


        # -------------------- Animation function -------------------------
        def animate(frame):
            #  ======== 3D animation =========
            if assemb3D: 
                # Clear previous collections
                for poly in poly_collections:
                    poly.remove()
                poly_collections.clear()
            
                # Get new polygon data for current frame
                current_pos = curve[frame]  # Assuming 0 for second parameter
                polygon_data = self.polygons_from_pos(current_pos)
            
                # Create and add new polygons
                for i, polygon in enumerate(polygon_data):
                    poly = Poly3DCollection(polygon, alpha=0.5, linewidths=1, edgecolors='k')
                    poly.set_edgecolor('0')
                    poly.set_facecolor(self.towers[i].color)
                    ax_3D.add_collection3d(poly) # type: ignore
                    poly_collections.append(poly)
            
            animated_points = []
            # ========= 2D animation of the energy and height graphs =========

            # Update the point position in the energy graph

            for graph in graphs:
                if graph != "assemb3D":
                    if graph_infos[graph]["multi_line"]:
                        points[graph].set_data([x_ax[frame]] * len(self.towers), [graph_infos[graph]["function"][i](curve[frame][0], curve[frame][1]) for i in range(len(self.towers))])  
                    else :
                        points[graph].set_data([x_ax[frame]], [graph_infos[graph]["function"](curve[frame][0], curve[frame][1])])  # type: ignore
                        animated_points.append(points[graph])

            return poly_collections + animated_points

        

        # if abs(x_ax[0] - x_ax[-1]) > deg2rad(0.1) and rotation or abs(x_ax[0] - x_ax[-1]) > 0.5 and not rotation:
        #     frames = [ i if i < len(curve) else len(curve) - (i % len(curve) + 1) for i in range(len(curve) * 2)]
        # else:
        step = max(1, len(curve) // 200)  # Adjust the step to have at most 200 frames
        frames = range(0, len(curve), step)
        # Create animation
        if animated :
            anim = FuncAnimation(fig, animate, frames=frames, interval=50, blit=False, repeat=True)
        
        plt.subplots_adjust(hspace=0.3, wspace=0.3)

        if save:
            if name == "":
                name = self.name
            if path == "":
                path = ORIGAMI_DIR_PATH + "/animations/"
            elif path[-1] != "\\" and path[-1] != "/":
                path += "/"

            if animated:
                anim.save(path + f"animation_{name}.gif", writer='pillow', fps=len(frames)/time, dpi=dpi) # type: ignore
                print(f"Saved animation to {path + f'animation_{name}.gif'}")
            else :
                animate(0)
                plt.savefig(path + f"img_{name}.svg") # type: ignore
                print(f"Saved graph to {path + f'animation_{name}.svg'}")
            plt.close()
            plt.clf()
        else:
            plt.show()



    def movement3D_rot(self, phi, start_pos : list[Number] | None = None):
        # phi = np.linspace(self.min_phi_stable() - deg2rad(10), self.max_phi_stable() + deg2rad(10), 100)
        sens = np.array([-1.0 if tower.chiral else 1.0 for tower in self.towers])
        # chiral_plus = sum(sens)
        # start = [tower.phi_1 if chiral else tower.phi_2 for tower, chiral in zip(self.towers, self.chiralities)]
        
        if start_pos is None:
            start_pos = [tower.phi_2 for tower in self.towers] * sens
        start = start_pos[1:]

        phi_0 = sum(start_pos)
        diff = abs(phi[0] - phi[1])
        ind = 0
        for i, p in enumerate(phi):
            if abs(p - phi_0) < diff:
                ind = i
                break 
        else :
            raise ValueError("phi_0 must be in the range of phi")
        phi = np.concatenate((phi[ind:], phi[:ind]))


        # print(start)

        curve = []
        for phi_i in phi:
            # print("phi =", rad2deg(phi_i))
            # phi_t = minimize(lambda x : self.U_simp_phi(phi_i, x), start, bounds=[(0, 2*np.pi)] * (len(self.towers) - 1)).x # graph_x_deriv=False, anim_graph=False, graph_limits=[0, np.pi]) 
            phi_t = min_search_grad(start, lambda x : self.U_simp_phi(phi_i, x)) # graph_x_deriv=False, anim_graph=False, graph_limits=[0, np.pi]) 
            phi_t = [abs(phi_) % (2 * np.pi ) for phi_ in phi_t]
            start = phi_t * sens[1:]
            phi0 = abs(phi_i - np.sum(start)) % (2*np.pi)
            phis = [phi0] + phi_t
            # print("phis :", [rad2deg(phi) for phi in phis], 'phi_i :', rad2deg(phi_i), 'start :', [rad2deg(s) for s in start])
            hs = [tower.h(abs(phi)) for tower, phi in zip(self.towers, phis)]
            curve.append([phis, hs])

        
        return curve, ind


    def movement3D_rot_trans(self, phi : list[Number] | list[int] | np.ndarray, h : list[Number] | np.ndarray, start_pos : list[Number] | None = None):
        """
        Search the height of each tower for each position of the movement, for a given phi and h movement.

        Parameters
        ----------
        phi : list[Number] | np.ndarray
            list of the total angle of the towers for each position of the movement, must be the same size as h
        h : list[Number] | np.ndarray
            list of the total height of the towers for each position of the movement, must be the same size as phi
        start_pos : list[Number] | None
            list of the initial position of the towers for the optimization, must be the same size as the number of towers * 2 (the first half for the phi and the second half for the h), if None, the initial position is taken as the fully extended position for all the towers
        
        Returns
        -------
        list[list[Number]]
            list of the phi and h of each tower for each position of the movement, the first element of the list is the phi and the second element is the h
        
        Raises
        ------
        ValueError
            If the length of start_pos is not equal to the number of towers, or if the sum of elements in start_pos is not in the range of h (or phi).

        """

        # ---------- initialisation ----------

        # initial position for the optimization, if not given as argument, we take the fully extended position for all the towers
        if start_pos is None or len(start_pos) != len(self.towers) * 2:
            start_pos = [tower.phi_2 * - (int(tower.chiral) * 2 - 1) for tower in self.towers] + [tower.h2 for tower in self.towers]
        
        n_towers = len(self.towers)

        if len(start_pos) != n_towers * 2:
            raise ValueError("The number of start positions must be equal to the number of towers") 
        
        if len(self.towers) == 1:
            raise ValueError("The movement3D_rot_trans function is not implemented for one tower, use movement3D_rot or movement3D_trans instead")

        start = start_pos[1:n_towers] + start_pos[n_towers+1:] 

        # ------------- Loop to find the height of each tower for each position of the movement -------------
        curve = []
        for i in range(len(h)):

            # If there are only 2 towers, we can use a minimisation for a function with one variable, otherwise, we need to use a minimisation for more than one variable and we need to add a constraint to ensure that the sum of the heights of the towers is equal to h_i
            if len(self.towers) == 1:
                start = []

            else:
                cons = ({'type': 'ineq', 'fun': lambda x:  h[i] - sum(x[n_towers-1:])})
                bounds = [(-np.pi, 0) if tower.chiral else (0, np.pi) for tower in self.towers[1:]] + [(0, tower.b) for tower in self.towers[1:]] 
                start = minimize(lambda x : self.U_constrained_h(phi[i], h[i], x[:n_towers-1], x[n_towers-1:]), start, bounds=bounds, constraints=cons, method="SLSQP", jac="2-point").x
            
            h0 = h[i] - np.sum(start[n_towers-1:])
            hs = [h0]
            hs.extend(start[n_towers-1:])

            phi0 = abs(phi[i] - np.sum(start[:n_towers-1])) % (2*np.pi)
            phis = [phi0]
            phis.extend(start[:n_towers-1])


            # we find the phi of each tower corresponding to the height found, and we add it to the curve
            curve.append([phis, hs])

        
        return curve
    

    def movement3D_trans(self, h, start_pos : list[Number] | None = None) -> list[list[list[Number]]]:


        # ---------- initialisation ----------

        # create an array of 1 and -1 depending on the chirality of the towers
        sens = np.array([-1.0 if tower.chiral else 1.0 for tower in self.towers])

        # initial position for the optimization, if not given as argument, we take the fully extended position for all the towers
        if start_pos is None:
            start_pos = [tower.h2 for tower in self.towers]
        start = start_pos[1:]

        # find the index of the position in h that is the closest to the initial position of the towers, to start the movement from there

        # ------------- Loop to find the height of each tower for each position of the movement -------------
        curve = []
        for h_i in h:

            # If there are only 2 towers, we can use a minimisation for a function with one variable, otherwise, we need to use a minimisation for more than one variable and we need to add a constraint to ensure that the sum of the heights of the towers is equal to h_i
            if len(self.towers) == 1:
                start = []
            # elif len(self.towers) == 2:
            #     # start = [minimize_scalar(lambda x : self.U_simp_h(h_i, [x]), start, bounds=(0, self.towers[1].b)).x] # type: ignore
            #     start = [min_search(start[0], lambda x : self.U_simp_h(h_i, [x]), tol = 1e-8, eps=1e-5)]
            #     # cons = ({'type': 'ineq', 'fun': lambda x:  h_i - sum(x)})
            #     # start = minimize(lambda x : self.U_simp_h(h_i, x), start, bounds=[(0, tower.b) for tower in self.towers[1:]], constraints=cons, method="SLSQP", jac="2-point").x
            
            else:
                cons = ({'type': 'ineq', 'fun': lambda x:  h_i - sum(x)})
                start = minimize(lambda x : self.U_simp_h(h_i, x), start, bounds=[(0, tower.b) for tower in self.towers[1:]], constraints=cons, method="SLSQP", jac="2-point").x
            
            h0 = h_i - np.sum(start)
            hs =  np.concatenate(([h0], start))

            # we find the phi of each tower corresponding to the height found, and we add it to the curve
            phis = [tower.phi_num(h) for tower, h in zip(self.towers, hs)] * sens
            # print("hs :", hs, "phis :", [rad2deg(phi) for phi in phis], 'h_i :', h_i, 'start :', start)
            curve.append([phis, hs])
        
        return curve
