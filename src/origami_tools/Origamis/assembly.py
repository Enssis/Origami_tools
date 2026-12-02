import numpy as np
import os
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch
from matplotlib.widgets import Button, Slider, RadioButtons
from scipy.optimize import minimize, minimize_scalar, shgo, root_scalar
from rich.progress import Progress

from ..Geometry import Point, Vec, Volume, Line
from ..Utils import min_search, rad2deg, deg2rad, min_search_grad, add_arrow_to_line2D, hex_to_hsv, hsv_to_hex, remove_from_list, even_odd_from_list, deriv_fun, hex_change_saturation
from .kresling import KOrigami
from . import get_origami_saves_dir
from .. import get_output_path
from ..Utils._types import Number


# path to the origami_tools directory, used for saving and loading the ko and kosa
ORIGAMI_DIR_PATH = get_origami_saves_dir() 
OUTPUT_PATH = get_output_path()


class KOSA:
    """
    Create a Kresling Origamis Serial Assembly. See :ref:`KOSA` for more examples and explanations.

    Parameters
    ----------
    ko : list[KOrigami]
        list of the Kresling origamis to assemble from the bottom to the top
    name : str, optional
        name of the KOSA (default is KOSA_n{n}_h{h1}-{h2}_r{r}C/A... for each ko, where n is the number of folds, h1 and h2 are the heights of the first and second stables positions, r is the radius of the ko, C/A is for chiral or achiral)
    
    Returns
    -------
    KOSA
        Assembly of the Kresling origamis
    
    Examples        
    --------
    >>> ko1 = KOrigami.from_eta(202.2, 174.6, 8, 90, 1.0)
    >>> ko2 = KOrigami.from_eta(183.5, 148.5, 8, 90, 1.0)
    >>> KOSA([ko1, ko2], "KOSA_1")
    KOSA with 2 KO, name : KOSA_1. 
        KO : 
        KOrigami_8_202.2_174.6_90.0_1.0 : n=8, l=202.2, b=174.6, r=90, h1=106.4679506062238, h2=166.23650469650363, m=1.0
        KOrigami_8_183.5_148.5_90.0_1.0 : n=8, l=183.5, b=148.5, r=90, h1=80.25576251523944, h2=129.93657138426232, m=1.0
    """


# ------------------ Creation of the assembly ------------------
# ==============================================================



    def __init__(self, ko : list[KOrigami], name : str =""):
        self.ko = ko
        
        # naming of the asssembly if no name where given 
        if name =="":
            n = self.ko[0].n
            
            self.name =  "KOSA_" 
            self.name += "n" + (str(n) if all(tower.n == n for tower in ko) else "diff") + "_"
            for i, tower in enumerate(ko):
                self.name += f"h{int(tower.h1*100)/100}-{int(tower.h2*100)/100}_r{tower.r}"
                self.name += f"C_{tower.c}"
                if i != len(ko) - 1:
                    self.name += "_"
        else :
            self.name = name 

        # intialisation of the volumes and patron attributes, they will be created when needed
        self.patron = None
        self.volumes = None

    @staticmethod
    def from_dict(d):
        """
        Create a KOSA from a dictionary
        Must be on the format of the :func:`KOSA.as_dict` function

        """
        ko = [KOrigami.from_dict(tower_d) for tower_d in d["ko"]]
        return KOSA(ko, d["name"])

    def copy(self):
        """
        Return a copy of the KOSA
        """
        ko = [tower.copy() for tower in self.ko]
        return KOSA(ko, self.name + "_copy")

    # function to load a KOSA from a json file, the json file must be a dict with the name of the assembly as key and the dict of the assembly as value
    @staticmethod
    def load(name, path = ""):
        """
            Load a KOSA from a json file.

            Parameters
            ----------
            name : str
                name of the assembly to load
            path : str, optional
                path to the json file (default is the path to ko saved with the :func:`get_origami_dir` function)
            
            Returns
            -------
            KOSA
                Assembly of the Kresling ko

            Raises
            ------
            FileNotFoundError
                If the path does not exist
            ValueError
                If the path is not a json file
                If the name does not exist in the json file

        """
        # set the default path to the saved_kosa.json file if no path is given
        if path == "":
            path = ORIGAMI_DIR_PATH + "saved_kosa.json"
        
        # raises error if the path does not exist or is not a json file
        if not os.path.exists(path):
            print(f"File {path} does not exist, it is created")
            os.makedirs(path)
            # raise FileNotFoundError(f"Le path {path} n'existe pas")
        if not path.endswith(".json"):
            raise ValueError(f"File {path} isn't a json file")

        with open(path, "r") as f:
            ko = json.load(f)
            if name not in ko.keys():
                raise ValueError(f"Le nom {name} n'existe pas dans le fichier {path}")
            return KOSA.from_dict(ko[name])



    # ------------------- INTERNAL FUNCTIONS -------------------
    # ==============================================================




    # Representation functions
    def __str__(self) -> str:
        return f"KOSA with {len(self.ko)} ko, name : {self.name}. \n KO : \n" + "\n".join([str(tower) for tower in self.ko])
    
    def __repr__(self) -> str:
        return self.__str__()
    
    def __getitem__(self, key) -> KOrigami:
        return self.ko[key]
    
    # -------------------- Save and Export functions --------------------

    # Function to convert the multi tower in a dict for json saving
    def as_dict(self):
        """
        Return a dictionary representation of the KOSA.
        The dictionary is in the format :: 
            {
                "name" : name of the assembly,
                "ko" : list of the ko in the assembly, each tower is a dict representation of the tower using the :func:`KOrigami.as_dict` function
            }

        Returns
        -------
        dict
            Dictionary representation of the KOSA

            
        Exemple
        -------
        >>> kt1 = KOrigami.from_eta(202.2, 174.6, 8, 90, 1.0)
        >>> kt2 = KOrigami.from_eta(183.5, 148.5, 8, 90, 1.0)
        >>> asm = KOSA([kt1, kt2], "KOSA_1")
        >>> asm.as_dict()
        {'name': 'KOSA_1',
        'ko': [{'n': 8,
        'l_0': 202.2,
        'b_0': 174.6,
        'r': 90,
        'h1': np.float64(106.4679506062238),
        'h2': np.float64(166.23650469650363),
        'm': 1.0,
        'a': np.float64(68.88301782571617),
        'r_p': np.float64(169.70665001321092),
        'color': '#5fc411',
        'inversed': False,
        'chiral': False},
        {'n': 8,
        'l': 183.5,
        'b': 148.5,
        'r': 90,
        'h1': np.float64(80.25576251523944),
        'h2': np.float64(129.93657138426232),
        'm': 1.0,
        'a': np.float64(68.88301782571617),
        'r_p': np.float64(139.8635118365792),
        'color': '#262e3c',
        'inversed': False,
        'chiral': False}]}
        """
        return {
            "name": self.name,
            "ko": [tower.as_dict() for tower in self.ko]
        }

    def as_csv(self, save=False, path = "", overwrite = False):
        """
            Print or save the assembly in a csv file in the directory given by the path, if the path is not given, the default output directory is used (see :func:`get_output_path` function).

            Parameters
            ----------
            save : bool, optional
                if True, save the csv file in the directory given by the path (default is False)
            path : str, optional
                path to the directory where the csv file will be saved
            overwrite : bool, optional
                if True, overwrite the csv file if it already exists (default is False)
            
            Raises
            ------
            FileNotFoundError
                If the path does not exist
        """

        if path != "":
            if not os.path.exists(path):
                raise FileNotFoundError(f"Path {path} does not exist")
            path += "/" if not path.endswith("/") else ""
            path += self.name + ".csv"
        # create the header of the csv file
        header = "index,l0,b0,r,n,m,h1,h2,c,stiffness_params\n"

        # create the line of the csv file
        lines = ""
        for i, tower in enumerate(self.ko):
            lines += f"{i},{tower.l_0},{tower.b_0},{tower.r},{tower.n},{tower.m},{tower.h1},{tower.h2},{tower.c},{tower.stiffness_params}\n"
    
        # write the csv file
        if save and (not os.path.exists(path) or overwrite):
            if path == "":
                path = OUTPUT_PATH + self.name + ".csv"  
            with open(path, "w") as f:
                f.write(header)
                f.write(lines)
        else :
            if os.path.exists(path) :
                raise FileExistsError(f"File {path} already exists, use overwrite=True to overwrite it")
            print(header)
            print(lines)


    # save the assembly in a json file, the json file is a dict with the name of the assembly as key and the dict of the assembly as value
    def save(self, path = "", overwrite = False):
        """
        Save the KOSA in a json file. By default the json file is saved in the Origami_tools directory with the name "saved_kosa.json". 

        Parameters
        ----------
        path : str, optional
            path to the json file (default is the path defined in the config, see :func:`get_origami_dir` function)
        overwrite : bool, optional
            if True, overwrite the saved tower with the same name if it already exists (default is False)
        
        Raises
        ------
        FileNotFoundError
            If the path does not exist
        ValueError
            If the path is not a json file
        """

        if path == "": # get default path to the saved_kosa.json file if no path is given
            path = ORIGAMI_DIR_PATH + "saved_kosa.json"

        # raise error if the path does not exist or is not a json file
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({}, f)
            print(f"Path {path} created")
        if not path.endswith(".json"):
            raise ValueError(f"{path} isn't a json file")

        with open(path, "r") as f:
            ko = json.load(f)
            if self.name in ko.keys() and not overwrite:
                raise ValueError(f"Tower with name {self.name} already exists in {path}, use overwrite=True to overwrite it")
        
        # add the assembly to the dict of ko and save it in the json file
        ko[self.name] = self.as_dict() 
        with open(path, "w") as f:
            json.dump(ko, f, indent=4)

        print(f"Assembly {self.name} saved in {path}")


    # --------------------- GET AND SET INFORMATIONS DATA ---------------------------------
    # =====================================================================================

    def stable_positions(self, analytic = False):
        shape_stables = []
        for ko in self.ko:
            shape_stables.append(ko.nb_stable())
            ko.calculate_stable_heights()

        stables_pos = [] 
        for i in range(sum(shape_stables)):
            indexs = np.unravel_index(i, shape_stables)
            position = Point(0, 0)
            for ko_i, j in enumerate(indexs):
                p = self[ko_i].get_stable(j, analytic)
                position = position + p
            stables_pos.append(position)
        return stables_pos


    def set_stiffness_from_dict(self, stiffness_params, normalize = False):
        for ko in self.ko:
            ko.set_stiffness_params_dict(stiffness_params, normalize)





    # -------------------- CREATION OF THE VOLUMES AND 3D REPRESENTATION --------------------
    # ==============================================================






    def create_volumes(self, pos : list[Point] | list[list[Number]] | None = None, base_rotation : Number = 0, **volumes_options):
        """
        Create the volumes of the assembly of ko, each tower is created with the :func:`KOrigami.create_volume` function

        Parameters
        ----------
        pos : list[Point] | None, optional
            list of positions for the representation, each position is a list of Point or list of list of Number, corresponding to (phi, h). If None, the height h2 of each tower is used and the corresponding phi is calculated (default is None)
        base_rotation : Number, optional
            rotation of the first tower (default is 0)
        **volumes_options : dict
            options for the :func:`KOrigami.create_volume` function, see the documentation of the function for more information
        
        Returns
        -------
        list[origami_tools.Geometry.Volume]
            list of volumes of each ko of the assembly
        """

        # h_rep : list of heights for the representation, if None, the height h2 of each tower is used
        volumes : list[Volume] = []
        if pos is not None and len(pos) != len(self.ko):
            raise ValueError("The number of heights must be equal to the number of ko or 1")

        volumes_options["rotation"] = base_rotation # rotation of the processed tower to have a continuity in the rotation for the 3D assembly    
        height = 0 # offset height for the actual tower, to have a continuity in the height for the 3D assembly

        for i, tower in enumerate(self.ko):
            if pos is None:
                pos_i = Point(tower.phi_2 * tower.c, tower.h2)
            else:
                pos_i = pos[i]

            tower_volume = tower.create_volume(pos_i[1], abs(pos_i[0]), **volumes_options)
            volumes_options["rotation"] += (abs(pos_i[0]) + np.pi / tower.n) * tower.c  # rotation of the next tower, to have a continuity in the rotation for the 3D assembly
            tower_volume.translate(Vec(0, 0, height)) # translate the tower to the right height, to have a continuity in the height for the 3D assembly
            height += pos_i[1]
            volumes.append(tower_volume)

        self.volumes = volumes    
        return volumes
    
    def polygons_from_pos(self, pos : list[Point], **volumes_options):
        """
        Get the vectors of the polygons of the assembly of ko, each tower is created with the :func:`KOSA.create_volumes` function. Used to create a 3D representation of the assembly of ko with matplotlib.
        
        Parameters
        ----------
        pos : list[Point]
            list of positions for the representation, each position is a list of Point, corresponding to (phi, h).
        
        Returns
        -------
        list[list[np.ndarray]]
            list of vectors of the polygons of each tower of the assembly

        """
        volumes = self.create_volumes(pos, **volumes_options)
        volumes_mesh = [volume.mesh_3D() for volume in volumes]
        return [volume_mesh.vectors for volume_mesh in volumes_mesh]

    def show_3D(self, pos : list[Point] | list[list[Number]] | None = None, recreate = True, camera_pos= [45, 0, 25], base_rotation : Number = 0, height_repr = None, save_svg = False, save_path = "", save_name = "", **volume_options):
        """
        Show a 3D representation of the assembly of ko, each tower is created with the :func:`KOrigami.create_volume` function.

        Parameters
        ----------
        pos : list[Point] | None, optional
            list of positions for the representation, each position is a list of Point, corresponding to (phi, h). If None, the height h2 of each tower is used and the corresponding phi is calculated (default is None)
        dynamic : str, optional
            if "slider", a slider is created to change the total height and the height of each ko (except the first one)
        recreate : bool, optional
            if True, recreate the volumes of the assembly, if False, use the previously created volumes (default is True)
        camera_pos : list[Number], optional
            list of 3 numbers, the first number is the azimuthal angle, the second number is the distance from the camera to the origin, and the third number is the elevation angle (default is [45, 0, 25])
        base_rotation : Number, optional
            rotation of the first tower (default is 0)
        height_repr : Number | None, optional
            height of the representation, if None, the height of the last tower is used
        save_svg : bool, optional
            if True, save the 3D representation as a svg file (default is False)
        save_path : str, optional
            path to the directory where the svg file will be saved, if empty, the svg file is saved in the default output folder (see :func:`get_origami_dir`) (default is "")
        """

        if self.volumes is None or recreate: # recreate the volumes if they are not created or if recreate is True
            self.volumes = self.create_volumes(pos, base_rotation=base_rotation, **volume_options) 
        volumes_mesh = [volume.mesh_3D() for volume in self.volumes]

        # create a 3D plot with matplotlib, the volumes are represented as polygons with the color of the tower
        figure = plt.figure()
        ax = figure.add_subplot(111, projection='3d')
        polys = [Poly3DCollection(volume_mesh.vectors, alpha=0.5) for volume_mesh in volumes_mesh] # type: ignore
        
        # Auto scale to the mesh size
        scale = volumes_mesh[-1].points.flatten() # type: ignore
        ax.auto_scale_xyz(scale, scale, scale) # type: ignore

        # if height rep, set z axis of the graph to it
        if height_repr is not None:
            ax.set_zlim(0, height_repr)
        else :
            if pos is None:
                h = [tower.h2 for tower in self.ko]
            else:
                h = [p[1] for p in pos]
            ax.set_zlim(0, sum(h))

        for i, poly in enumerate(polys):
            poly.set_edgecolor('0')
            poly.set_facecolor(self.ko[i].color)
            ax.add_collection3d(poly) # type: ignore
        ax.set_aspect('equal')

        ax.set_title(self.name)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z') # type: ignore
        ax.grid(False) # type: ignore

        ax.azim = camera_pos[0] # type: ignore
        ax.dist = camera_pos[1] # type: ignore
        ax.elev = camera_pos[2] # type: ignore

        # save the figure as a svg file
        if save_svg:
            if save_path == "":
                save_path = OUTPUT_PATH + "Kresling_assemblies/"
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            if save_name == "":
                save_name = self.name
            plt.savefig(save_path + f"{save_name}.svg")
            print(f"Saved {save_name}.svg in {save_path}")

        plt.show()  


    def animate_3D(self, list_pos : list[list[Point]], camera_pos= [45, 0, 25], slider=False, max_height = None, save=False, save_options={}, **volume_options):
        """
        Plot a 3D animation of the assembly of ko. 

        Parameters
        ----------
        list_pos : list[list[Point]]
            list of list of positions for the representation, each position is a list of Point, corresponding to (phi, h).
        camera_pos : list[Number], optional
            list of 3 numbers, the first number is the azimuthal angle, the second number is the distance from the camera to the origin, and the third number is the elevation angle (default is [45, 0, 25])
        slider : bool, optional
            if True, a slider is created to change the total height and the height of each ko (except the first one)
        max_height : Number, optional
            maximum height of the representation, if None, the maximum height of the last tower is used
        save : bool, optional
            if True, save the animation as a gif file (default is False)
        save_options : dict, optional
            options for the save function like path, name, time, dpi.
        **volume_options : dict
            options for the :func:`KOrigami.create_volume` function, see the documentation of the function for more information
        """


        if len(list_pos) == 0:
            raise ValueError("The list of positions is empty")
        if len(list_pos[0]) != len(self.ko):
            raise ValueError("The number of positions must be equal to the number of ko")

        figure = plt.figure()
        ax = figure.add_subplot(111, projection='3d')
        
        # Auto scale to the mesh size
        ax.set(xlim3d=(-self.ko[0].r, self.ko[0].r), xlabel='X')
        ax.set(ylim3d=(-self.ko[0].r, self.ko[0].r), ylabel='Y')
        ax.set(zlim3d=(0, self.max_height_stable() * 1.1 if max_height is None else max_height), zlabel='Z')
        ax.set_xticks(np.linspace(-self.ko[0].r, self.ko[0].r, 5))
        ax.set_yticks(np.linspace(-self.ko[0].r, self.ko[0].r, 5))
        ax.set_aspect('equal')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z') # type: ignore
        ax.grid(False) # type: ignore

        ax.azim = camera_pos[0] # type: ignore
        ax.dist = camera_pos[1] # type: ignore
        ax.elev = camera_pos[2] # type: ignore

        legend_elements = [Patch(facecolor=self.ko[i].color, edgecolor=None, label=f'Tower {i+1}') for i in range(len(self.ko))]
        ax.legend(handles=legend_elements, loc="upper left")
        
        poly_collections = []

        def animate(frame):
            #  ======== 3D animation =========
            # Clear previous collections
            for poly in poly_collections:
                poly.remove()
            poly_collections.clear()
        
            # Get new polygon data for current frame
            current_pos = list_pos[frame]  # Assuming 0 for second parameter
            polygon_data = self.polygons_from_pos(current_pos, **volume_options)
        
            # Create and add new polygons
            for i, polygon in enumerate(polygon_data):
                poly = Poly3DCollection(polygon, alpha=0.5, linewidths=1, edgecolors='k')
                poly.set_edgecolor('0')
                poly.set_facecolor(self.ko[i].color)
                ax.add_collection3d(poly) # type: ignore
                poly_collections.append(poly)

            return poly_collections

        step = max(1, len(list_pos) // 200)  # Adjust the step to have at most 200 frames
        frames = range(0, len(list_pos), step)
        # Create animation

        if slider:
            slider_ax = figure.add_axes((0.01, 0.1, 0.03, 0.8))
            slider = Slider(slider_ax, 'Frame', 0, len(list_pos) - 1, valinit=0, valstep=1, orientation="vertical")

            def update_slider(val):
                frame = int(slider.val)
                animate(frame)
                figure.canvas.draw_idle()

            update_slider(0)
            slider.on_changed(update_slider)
        else :
            anim = FuncAnimation(figure, animate, frames=frames, interval=50, blit=False, repeat=True)

        if save:
            keys = save_options.keys()
            if "name" in keys and save_options["name"] != "":
                name = save_options["name"]
            else :
                name = self.name
            
            if "path" in keys and save_options["path"] != "":
                path = save_options["path"]
                if path[-1] != "\\" and path[-1] != "/":
                    path += "\\"
                if not os.path.exists(path):
                    os.makedirs(path)
            else :
                path = OUTPUT_PATH + "animations\\"

            if "time" in keys and save_options["time"] != "" and isinstance(save_options["time"], Number) and save_options["time"] > 0:
                time = save_options["time"]
            else :
                time = 5

            if "dpi" in keys and save_options["dpi"] != "" and isinstance(save_options["dpi"], Number) and save_options["dpi"] > 0:
                dpi = save_options["dpi"]
            else :
                dpi = 100



            if slider:
                anim = FuncAnimation(figure, animate, frames=frames, interval=50, blit=False, repeat=True)

            anim.save(path + f"animation_{name}.gif", writer='pillow', fps=len(frames)/time, dpi=dpi) #type: ignore
            print(f"Saved animation_{name}.gif in {path}")
            plt.close()
            plt.clf()
        else:
            plt.show()


    ## -------------------- Configurations --------------------------------------
    # ===========================================================================





    def phis_config(self, pos : list[int]):
        """
        Get the list of phis to be in a certain combination of high and low stable positions for each tower.

        Parameters
        ----------
        pos : list[int]
            list of 0 and 1, where 0 is the low stable position and 1 is the high stable position for each tower
        
        Returns
        -------
        list[Number]
            list of phis for each tower to be in the specified combination of stable positions
        
        Raises
        ------
        ValueError
            If the number of positions is not equal to the number of ko
        """
        if len(pos) != len(self.ko):
            raise ValueError("The number of positions must be equal to the number of ko")
        sens = np.array([tower.c for tower in self.ko])
        return [tower.phi_2 if pos[i] else tower.phi_1 for i, tower in enumerate(self.ko)] * sens

    def phis_full_extended(self):
        """
        Get the list of phis to be in the fully extended configuration for each tower.
        
        Returns
        -------
        list[Number]
            list of phis for each tower to be in the fully extended configuration
        """
        return self.phis_config([1 for _ in self.ko])

    def phis_full_contracted(self):
        """
        Get the list of phis to be in the fully contracted configuration for each tower.

        Returns
        -------
        list[Number]
            list of phis for each tower to be in the fully contracted configuration
        """
        return self.phis_config([0 for _ in self.ko])

    def min_phi_stable(self):
        """
        Get the minimum rotation phi total of the assembly to be in a stable configuration. 

        Returns
        -------
        Number
            Minimum rotation phi total of the assembly to be in a stable configuration
        
        """
        phi = 0
        for _, tower in enumerate(self.ko):
            if tower.c == -1:
                phi -= tower.phi_1
            else:
                phi += tower.phi_2  
        return phi
    
    def max_phi_stable(self):
        """
        Get the maximum rotation phi total of the assembly to be in a stable configuration.

        Returns
        -------
        Number
            Maximum rotation phi total of the assembly to be in a stable configuration
        """
        phi = 0
        for _, tower in enumerate(self.ko):
            if tower.c == -1:
                phi -= tower.phi_2
            else:
                phi += tower.phi_1  
        return phi

    def pos_from_heights(self, heights : list[Number]):
        """
        Get the list of positions (phi, h) for each tower to be in a certain combination of heights.

        Parameters
        ----------
        heights : list[Number]
            list of heights for each tower
        
        Returns
        -------
        list[Point]
            list of positions (phi, h) for each tower to be in the specified combination of heights
        
        Raises
        ------
        ValueError
            If the number of heights is not equal to the number of ko
        """
        if len(heights) != len(self.ko):
            raise ValueError("The number of heights must be equal to the number of ko")
        
        pos = []
        for i, tower in enumerate(self.ko):
            pos.append(Point(tower.phi(heights[i]), heights[i]))
        
        return pos


    def heights_config(self, pos : list[int]):
        """
        Get the list of heights to be in a certain combination of high and low stable positions for each tower.

        Parameters
        ----------
        pos : list[int]
            list of 0 and 1, where 0 is the low stable position and 1 is the high stable position for each tower
        
        Returns
        -------
        list[Number]
            list of heights for each tower to be in the specified combination of stable positions
        
        Raises
        ------
        ValueError
            If the number of positions is not equal to the number of ko
        """
        if len(pos) != len(self.ko):
            raise ValueError("The number of positions must be equal to the number of ko")
        return [tower.h2 if pos[i] else tower.h1 for i, tower in enumerate(self.ko)]

    def heights_full_extended(self):
        """
        Get the list of heights to be in the fully extended configuration for each tower.

        Returns
        -------
        list[Number]
            list of heights for each tower to be in the fully extended configuration
        """
        return self.heights_config([1 for _ in self.ko])

    def heights_full_contracted(self):
        """
        Get the list of heights to be in the fully contracted configuration for each tower.

        Returns
        -------
        list[Number]
            list of heights for each tower to be in the fully contracted configuration
        """
        return self.heights_config([0 for _ in self.ko])
    
    def max_height_stable(self):
        """
        Get the maximum height h total of the assembly to be in a stable configuration.

        Returns
        -------
        Number
            Maximum height h total of the assembly to be in a stable configuration
        """
        return sum([tower.h2 for tower in self.ko])

    def min_height_stable(self):
        """
        Get the minimum height h total of the assembly to be in a stable configuration.

        Returns
        -------
        Number
            Minimum height h total of the assembly to be in a stable configuration
        """
        return sum([tower.h1 for tower in self.ko])

    def min_height(self):
        """
        Get the minimum height h total of the assembly.

        Returns
        -------
        Number
            Minimum height h total of the assembly
        """
        return sum([tower.min_h for tower in self.ko])

    def max_height(self):
        """
        Get the maximum height h total of the assembly.

        Returns
        -------
        Number
            Maximum height h total of the assembly
        """
        return sum([tower.max_h for tower in self.ko])


    # -------------------- Energy and derivatives -----------------------
    # ===================================================================






    def U(self, positions : list[Point] |np.ndarray) -> Number:
        """
        Energy of the assembly of ko for a given configuration of angles phi and heights h.

        Parameters
        ----------
        positions : list[Point] | np.ndarray
            list of positions for each tower, each point is a list of 2 numbers, the first number is the angle phi and the second number is the height. The list must be the same size as the number of ko

        Returns
        -------
        Number
            Energy of the assembly of ko for the given configuration of angles phi and heights h

        Raises
        ------
        ValueError
            If the number of ko is not equal to the number of phi or h
        """

        if len(positions) != len(self.ko):
            raise ValueError("The number of ko must be equal to the number of phi, h")

        U_tot = 0
        for i in range(len(self.ko)):
            tower = self.ko[i]
            U_tot += tower.U(positions[i]) # add the energy of each tower to the total energy of the assembly 

        return U_tot

    def U_constrained_phi_h(self, pos_tot : Point, pos : list[Point]):
            """
            Calculate the energy of the assembly of ko for a given total angle phi_tot and total height h_tot, and a list of angles phis and heights hs for each tower, the first angle and height are deduced from the total angle and height and the other angles and heights.
    
            Parameters
            ----------
            pos_tot : Point
                total angle phi_tot and total height h_tot of the assembly of ko
            pos : list[Point]
                list of angles phis and heights hs for each tower, must be the same size as the number of ko - 1, the first angle and height are deduced from the total angle and height and the other angles and heights
            
            Returns
            -------
            Number
                Energy of the assembly of ko for the given total angle phi_tot, total height h_tot and the list of angles phis and heights hs for each tower
    
            Raises
            ------
            ValueError
                If the number of phis or heights is not equal to the number of ko - 1 or to the number of ko (in this case, the first angle and height are removed automatically from the list of phis and heights)
            """
    
            # verify the number of positions
            if len(pos) == len(self.ko):
                pos = pos[1:] 
            elif len(pos) != len(self.ko) - 1:
                raise ValueError(f"The number of position must be equal to the number of ko - 1. len(pos) = {len(pos)}, len(ko) = {len(self.ko)}")
    
            # calculate the first angle and height from the total angle and height and the other angles and heights

            pos_0 = pos_tot - Point.sum(pos)
            pos_0 = Point(pos_0.x % (2*np.pi), pos_0.y)
            pos_full = [pos_0]
            pos_full.extend(pos)
    
            return self.U(pos_full)

    # -------------------- Energy and derivatives with respect to h -----------------------

    def U_h(self, h : list[Number]) -> tuple[Number, list[Number]]:
        """
        Energy of the assembly of ko for a given configuration of heights h. use the phi(h) relation of each ko (see :func:`KT.U_h`).

        Parameters
        ----------
        h : list[Number]
            list of heights h for each tower, must be the same size as the number of ko

        Returns
        -------
        Tuple[Number, list[Number]]
            1. Energy of the assembly of ko for the given configuration of heights h
            2. List of angles phi for each tower corresponding to the given configuration of heights h

        Raises
        ------
        ValueError
            If the number of ko is not equal to the number of h
        """
        if len(h) != len(self.ko):
            raise ValueError("The number of ko must be equal to the number of h")
        
        U_tot = 0
        phis = []
        for i in range(len(self.ko)):
            tower = self.ko[i]
            U_t, phi = tower.U_h(h[i])
            U_tot += U_t
            phis.append(phi)

        return U_tot, phis 

    def U_constrained_h(self, h_tot, h) -> tuple[Number, list[Number]]:
        """
        Calculate the energy of the assembly of ko for a given total height h_tot and a list of heights h for each tower, the first height is deduced from the total height and the other heights.

        Parameters
        ----------
        h_tot : Number
            total height of the assembly of ko
        h : list[Number]
            list of heights for each tower, must be the same size as the number of ko - 1, the first height is deduced from the total height and the other heights
        
        Returns
        -------
        Tuple[Number, list[Number]]
            1. Energy of the assembly of ko for the given configuration of heights h
            2. List of angles phi for each tower corresponding to the given configuration of heights h
        """

        # verify the number of hs
        if len(h) == len(self.ko):
            h = h[1:] 
        elif len(h) != len(self.ko) - 1:
            raise ValueError(f"The number of heights must be equal to the number of ko - 1. len(h) = {len(h)}, len(ko) = {len(self.ko)}, h={h}")

        h0 = h_tot - np.sum(h)
        hs = [h0] 
        hs.extend(np.array(h))

        
        return self.U_h(hs) 


    def dU_dh(self, h : list[Number]):
        """
        Get the derivatives of the energy of the assembly of ko (force) with respect to the heights h for a given configuration of heights h. use the phi(h) relation of each ko (see :func:`KT.deriv_u_h`).

        Parameters
        ----------
        h : list[Number]
            list of heights h for each tower, must be the same size as the number of ko

        Returns
        -------
        Number
            Derivative of the energy of the assembly of ko with respect to the heights h for the given configuration of heights h
        """
        if len(h) != len(self.ko):
            raise ValueError("The number of ko must be equal to the number of h")
        
        dU_dh_tot = 0
        for i in range(len(self.ko)):
            tower = self.ko[i]
            dU_dh_tot += tower.dU_h(h[i])
        return dU_dh_tot

    def dU_dh_2(self, h_i : Number, h_tot : Number, index : int = 1) -> Number:
        """
        Get the derivative for a fixed height h_tot of the energy of the assembly of ko (force) with respect to the height h_i of the tower at index i for a given configuration of heights h. use the phi(h) relation of each ko (see :func:`KOrigami.dU_h`).

        Only work for two ko for now

        Parameters
        ----------
        h_tot : Number
            total height of the assembly of ko
        h_i :Number
            height of the tower at index i
        index : int
            index of the tower for which the derivative is calculated

        Returns
        -------
        Number
            Derivative of the energy of the assembly of ko with respect to the height h_i of the tower at index i for the given configuration of heights h
        """

        if index < 0 or index >= len(self.ko):
            raise ValueError("Index must be between 0 and the number of ko - 1")

        if len(self.ko) == 2:
            h_j = h_tot - h_i
            # print(f"h_i = {h_i}, h_j = {h_j}, h_tot = {h_tot}")
            dU_dh_i = self.ko[index].dU_h(h_i)
            dU_dh_j = self.ko[1-index].dU_h(h_j)
            # print(f"dU_dh_i = {dU_dh_i}, dU_dh_j = {dU_dh_j}")
            return dU_dh_i - dU_dh_j # type: ignore

        return -1


    def dU_hc_dh_i(self, h_tot : Number, h_ko : list[Number], index : int = 1) -> Number:
        """
        Get the derivative for a fixed height h_tot of the energy of the assembly of ko (force) with respect to the height h_i of the tower at index i for a given configuration of heights h. use the phi(h) relation of each ko (see :func:`KOrigami.dU_h`).

        Only work for two ko for now

        Parameters
        ----------
        h_tot : Number
            total height of the assembly of ko
        h_ko : list[Number]
            list of heights for each tower, must be the same size as the number of ko
        index : int
            index of the tower for which the derivative is calculated

        Returns
        -------
        Number
            Derivative of the energy of the assembly of ko with respect to the height h_i of the tower at index i for the given configuration of heights h
        """

        if index < 0 or index >= len(self.ko):
            raise ValueError("Index must be between 0 and the number of ko - 1")
        if len(h_ko) == len(self.ko):
            h_ko = h_ko[1:]
        elif len(h_ko) != len(self.ko) - 1:
            raise ValueError(f"The number of heights must be equal to the number of ko - 1. len(h_ko) = {len(h_ko)}, len(ko) = {len(self.ko)}")
    
        return self.ko[index].dU_h(h_ko[index - 1]) - self.ko[0].dU_h(h_tot - np.sum(h_ko))


    def Hessian_h_constrained(self, h_tot : Number, h_ko : list[Number]) -> np.ndarray:

        if len(h_ko) == len(self.ko):
            h_ko = h_ko[1:]
        elif len(h_ko) != len(self.ko) - 1:
            raise ValueError(f"The number of heights must be equal to the number of ko - 1. len(h_ko) = {len(h_ko)}, len(ko) = {len(self.ko)}")

        H = np.zeros((len(self.ko) - 1, len(self.ko) - 1))

        for i in range(len(self.ko) - 1):
            for j in range(len(self.ko) - 1):
                if j < i:
                    H[i, j] = self.ko[0].d2_U_h2(0, h_tot - np.sum(h_ko))
                elif j == i:
                    # print(f"Calculating H[{i}, {j}] for h_ko = {h_ko}")
                    # U_d2h2_i = self.ko[i+1].d2_U_h2(0, h_ko[i])
                    # U_d2h2_0 = self.ko[0].d2_U_h2(0, h_tot - np.sum(h_ko))
                    # print(f"dU_dh2 for tower {i+1} at h = {h_ko[i]}: {U_d2h2_i}")
                    # print(f"dU_dh2 for tower {0} at h = {h_tot - np.sum(h_ko)}: {U_d2h2_0}")
                    H[i, j] = self.ko[i+1].d2_U_h2(0, h_ko[i]) + self.ko[0].d2_U_h2(0, h_tot - np.sum(h_ko))
                else:
                    H[i, j] = H[j, i]

        return H


    def d2U_dh2(self, positions : list[Point]):
        """
        Get the second derivatives of the energy of the assembly of ko (stiffness) with respect to the heights h for a given configuration of angles phi and heights h. use the phi(h) relation of each ko (see :func:`KOrigami.d2_U_h2`).

        Parameters
        ----------
        positions : list[Point]
            list of positions for each tower, each point is a list of 2 numbers, the first number is the angle phi and the second number is the height. The list must be the same size as the number of ko

        Returns
        -------
        Number
            Second derivative of the energy of the assembly of ko with respect to the heights h for the given configuration of angles phi and heights h

        Raises
        ------
        ValueError
            If the number of ko is not equal to the number of phi or h
        """
        if len(positions) != len(self.ko) :
            raise ValueError("The number of ko must be equal to the number of positions")
        
        d2U_dh2_tot = 0
        # return deriv_fun(lambda h : self.dU_dh(h), deps=1e-5)([p.y for p in positions])
        for i in range(len(self.ko)):
            tower = self.ko[i]
            d2U_dh2_tot += tower.d2_U_h2(positions[i].x, positions[i].y)
        return d2U_dh2_tot



        # -------------------- Energy and derivatives with respect to phi -----------------------



    def U_phi(self, phi : list[Number]):
        """
        Energy of the assembly of ko for a given configuration of rotations phi. use the h(phi) relation of each ko (see :func:`KOrigami.U_phi`).

        Parameters
        ----------
        phi : list[Number]
            list of angles phi for each tower, must be the same size as the number of ko

        Returns
        -------
        Number
            Energy of the assembly of ko for the given configuration of rotations phi

        Raises
        ------
        ValueError
            If the number of ko is not equal to the length of phi
        """
        if len(phi) != len(self.ko):
            raise ValueError("The number of ko must be equal to the number of phi, h")
        
        U_tot = 0
        hs = []
        for i in range(len(self.ko)):
            tower = self.ko[i]
            U, h = tower.U_phi(phi[i])
            # print(f"Tower {i+1}: phi = {phi[i]}, h = {h}, U = {U}")
            U_tot += U
            hs.append(h) 
        return U_tot, hs



    def U_constrained_phi(self, phi_tot : Number, phi : list[Number] | np.ndarray):
        """
        Calculate the energy of the assembly of ko for a given total angle phi_tot and a list of angles phis for each tower, the first angle is deduced from the total angle and the other angles.

        Parameters
        ----------
        phi_tot : Number
            total angle of the assembly of ko
        phis : list[Number]
            list of angles for each tower, must be the same size as the number of ko - 1, the first angle is deduced from the total angle and the other angles
        
        Returns
        -------
        Number
            Energy of the assembly of ko for the given total angle phi_tot and the list of angles phis for each tower

        Raises
        ------
        ValueError
            If the number of phis is not equal to the number of ko - 1 or to the number of ko (in this case, the first angle is removed automatically from the list of phis)
        """

        # verify the number of phis
        if len(phi) == len(self.ko):
            phi = phi[1:] 
        elif len(phi) != len(self.ko) - 1:
            raise ValueError(f"The number of phis must be equal to the number of ko - 1. len(phis) = {len(phi)}, len(ko) = {len(self.ko)}")

        phi = [abs(phi[i]) * self[i+1].c for i in range(len(phi))] # assure the phis are in the right direction depending on the chirality of the ko
        # calculate the first angle from the total angle and the other angles
        phi0 = phi_tot - np.sum(phi)
        phis = [phi0] 
        phis.extend(np.array(phi))
        # print(f"phi_tot = {phi_tot}, phi0 = {phi0}, phi = {phi}, phis = {phis}")
        # phis = [phi % (2 * np.pi) for phi in phis] # assure all phis are in [0, 2pi]

        return self.U_phi(phis)
    
    
    def dU_dphi(self, positions : list[Point]):
        """
        Get the derivatives of the energy of the assembly of ko (force) with respect to the angles phi for a given configuration of angles phi and heights h. use the phi(h) relation of each ko (see :func:`KOrigami.deriv_u_phi`).

        Parameters
        ----------
        positions : list[Point]
            list of positions for each tower, each point is a list of 2 numbers, the first number is the angle phi and the second number is the height. The list must be the same size as the number of ko

        Returns
        -------
        Number
            Derivative of the energy of the assembly of ko with respect to the angles phi for the given configuration of angles phi and heights h

        Raises
        ------
        ValueError
            If the number of ko is not equal to the number of phi or h
        """
        if len(positions) != len(self.ko):
            raise ValueError("The number of ko must be equal to the number of positions")
        
        dU_dphi_tot = 0
        for i in range(len(self.ko)):
            tower = self.ko[i]
            dU_dphi_tot += tower.dU_phi(positions[i])
        return dU_dphi_tot

    def dU_dphi_2(self, phi_i : Number, phi_tot : Number, index : int = 1) -> Number:
            """
            Get the derivative for a fixed rotation phi_tot of the energy of the assembly of ko (force) with respect to the height phi_i of the tower at index i for a given configuration of rotation phi. use the h(phi) relation of each ko (see :func:`KOrigami.dU_h`).
    
            Only work for two ko for now
    
            Parameters
            ----------
            h_tot : Number
                total height of the assembly of ko
            h_i :Number
                height of the tower at index i
            index : int
                index of the tower for which the derivative is calculated
    
            Returns
            -------
            Number
                Derivative of the energy of the assembly of ko with respect to the height h_i of the tower at index i for the given configuration of heights h
            """
    
            if index < 0 or index >= len(self.ko):
                raise ValueError("Index must be between 0 and the number of ko - 1")
    
            if len(self.ko) == 2:
                phi_j = phi_tot - phi_i * self.ko[index].c
                # print(f"h_i = {h_i}, h_j = {h_j}, h_tot = {h_tot}")
                dU_dh_i = self.ko[index].dU_phi(phi_i)
                dU_dh_j = self.ko[1-index].dU_phi(phi_j)
                # print(f"dU_dh_i = {dU_dh_i}, dU_dh_j = {dU_dh_j}")
                return dU_dh_i - dU_dh_j # type: ignore
    
            return -1


    
    # TODO
    def d2U_dphi2(self, phi : list[Number], h : list[Number]):
        """
        /!\\ This function is not implemented yet, it will be implemented in the future /!\\

        Get the second derivatives of the energy of the assembly of ko (stiffness) with respect to the angles phi for a given configuration of angles phi and heights h. use the phi(h) relation of each ko (see :func:`KOrigami.d2_U_phi2`).
        
        Parameters
        ----------
        phi : list[Number]
            list of angles phi for each tower, must be the same size as the number of ko
        h : list[Number]
            list of heights h for each tower, must be the same size as the number of ko
        
        Returns
        -------
        Number
            Second derivative of the energy of the assembly of ko with respect to the angles phi for the given configuration of angles phi and heights h

        Raises
        ------
        ValueError
            If the number of ko is not equal to the number of phi or h
        """
        if len(phi) != len(self.ko) or len(h) != len(self.ko):
            raise ValueError("The number of ko must be equal to the number of phi, h")
        d2U_dh2_tot = 0
        for i in range(len(self.ko)):
            tower = self.ko[i]
            d2U_dh2_tot += 0
        return d2U_dh2_tot





    ## -------------------- Calculate the movement of the assembly --------------------
    # =================================================================================


    def movement_translation(self, h, start_pos : list[Number] | None = None) -> list[list[Point]]:
        """
        Calculate the movement of the assembly of ko for a given list of heights h. The movement is calculated by finding the height of each tower for each position of the movement, and then finding the corresponding phi of each tower. The movement is returned as a list of positions, where each position is a list of 2 lists, the first list is the list of phis for each tower, and the second list is the list of heights for each tower.

        Parameters
        ----------
        h : list[Number]
            list of heights for the movement, must be in the range of the minimum and maximum height of the assembly
        start_pos : list[Number] | None, optional
            initial position of the ko for the movement, if None, the fully extended position of each tower is used (default is None)
            
        Returns
        -------
        list[list[Point]]
            Path of the movement, path is a list of the same length as h with each element being a list of points representing the position of each tower.
            Point is (phi, h) where phi is the angle of the tower and h is the height of the tower.
        
        Raises
        ------
        ValueError
            If the list of heights h is empty.
            If an initial position is not attainable for the tower. 
        """
    
        # ---------- initialisation ----------

        if len(h) == 0:
            raise ValueError("The list of heights h is empty")


        # create an array of 1 and -1 depending on the chirality of the ko
        sens = np.array([tower.c for tower in self.ko])

        # initial position for the optimization, if not given as argument, we take the fully extended position for all the ko
        if start_pos is None:
            start_pos = [tower.h2 for tower in self.ko]
        else :
            if len(start_pos) != len(self.ko):
                raise ValueError("The number of initial positions must be equal to the number of ko")
            for i, start_h in enumerate(start_pos):
                if start_h < 0 or start_h > self.ko[i].max_h:
                    raise ValueError(f"The initial position of each ko must be in the range of the minimum and maximum height of the tower. The initial position of tower {i} is {start_h} which is not in the range of [0, {self.ko[i].max_h}]")
        start = start_pos[1:]

        # find the index of the position in h that is the closest to the initial position of the ko, to start the movement from there

        # ------------- Loop to find the height of each tower for each position of the movement -------------
        curve = []
        for h_i in h:

            # if there is only one tower, we don't need to optimize, we just take the height of the tower as the total height. In this case bifurcations are not possible, so we don't need to check for them
            if len(self.ko) == 1:
                start = []
            else:
                cons = ({'type': 'ineq', 'fun': lambda x:  h_i - sum(x)})
                start = minimize(lambda x : self.U_constrained_h(h_i, x)[0], start, bounds=[(0, tower.max_h) for tower in self.ko[1:]], constraints=cons, method="SLSQP", jac="2-point", tol=1e-12).x
            
            h0 = h_i - np.sum(start)
            hs =  np.concatenate(([h0], start))

            # find the corresponding phi of each tower for the given height, using the phi(h) relation of each tower and the chirality of each tower
            points = [Point(tower.phi(h) * tower.c, h) for tower, h in zip(self.ko, hs)]
            curve.append(points)
        
        return curve

    def bifurcation_research_multivar_not_working(self, x_vals : list[Number] | np.ndarray, rotation = False, exact : bool = True, nb_pts = 100, save = False, save_path = "", verbose=True) -> list[list[list[Point]]]:

        #list of 2D points corresponding to the maximum of energy fn
        extremums_pos = [[] for _ in range(len(x_vals))]
        nb_extremums = 0 # number max of extremums fund. Used to remake the lists with the same number of points 


        def get_inter_val(i_ko : int, pc : Number):
            return self[i_ko].max_h * pc if not rotation else self[i_ko].max_phi * pc

        with Progress() as progress:
            task = progress.add_task("[cyan]Calculating bifurcation...", total=len(x_vals), visible=verbose)

            for i, xi in enumerate(x_vals):
                progress.update(task, advance=1)
                for j in range(nb_pts**(len(self.ko) - 1)):
                    # print(j, [nb_pts] * (len(self.ko) - 1))
                    indexs = np.unravel_index(j, [nb_pts] * (len(self.ko) - 1)) # get the index of the point in the grid of points for each tower
                    x_ko = [get_inter_val(i_ko, float(index) / nb_pts) for i_ko, index in enumerate(indexs)]
                    if sum(x_ko) > xi:
                        continue
                    passed = True
                    for k in range(len(x_ko)): # check if the point is an extremum of the energy function by checking if the derivative is close to zero
                        if abs(self.dU_hc_dh_i(xi, x_ko, index=k+1)) > 1e-5:
                            passed = False
                            break
                    if not passed:
                        continue
                    # print(f"Found pre extremum at h = {xi}, h_ko = {x_ko}")
                    # H = self.Hessian_h_constrained(xi, x_ko)
                    # print(f"Hessian = {H}")
                    # if np.linalg.det([[1]]) < 0: # check if the point is a maximum of the energy function by checking if the Hessian is negative definite
                    # print(f"Found extremum at h = {xi}, h_ko = {x_ko}")
                    y_vals = self.pos_from_heights([xi - sum(x_ko)] + x_ko)
                    # print(y_vals)
                    extremums_pos[i].append(y_vals)
                    nb_extremums = max(nb_extremums, len(extremums_pos[i]))

                        
        correct_pos_extrem = []
        for i in range(nb_extremums):
            # remake the list of extremums to have the same number of points, if there is not enough extremum, we duplicate the first one
            if i %2 == 0:
                correct_pos_extrem.append([(extremums_pos[j][i] if len(extremums_pos[j]) > i else correct_pos_extrem[i-2][j]) if len(extremums_pos[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos))])
            else:
                correct_pos_extrem.append([(extremums_pos[j][i] if len(extremums_pos[j]) > i else (correct_pos_extrem[i-2][j] if len(extremums_pos[j]) > 1 else [Point(np.nan, np.nan), Point(np.nan, np.nan)])) if len(extremums_pos[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos))])
        if save:
            if save_path == "":
                save_path = OUTPUT_PATH + "Assemblies_Bifurcations/" + self.name + "/"
            if not os.path.exists(save_path):
                os.makedirs(save_path)

            np.save(save_path + f"trans_h.npy", x_vals)
            np.save(save_path + f"trans_extr_pos_corrected.npy", correct_pos_extrem)
            print(f"Saved trans_h.npy, trans_extr_pos_corrected.npy in {save_path} ")



        return correct_pos_extrem


    def bifurcation_research_multivar(self, x_vals : list[Number] | np.ndarray, rotation = False, exact : bool = True, nb_pts = 100, save = False, save_path = "", verbose=True) -> tuple[list[list[list[Point]]], list[list[list[Point]]]]:

        #list of 2D points corresponding to the maximum of energy fn
        extremums_pos_stable = [[] for _ in range(len(x_vals))]
        extremums_pos_unstable = [[] for _ in range(len(x_vals))]
        energy_extremums_stable = [[] for _ in range(len(x_vals))]
        energy_extremums_unstable = [[] for _ in range(len(x_vals))]
        nb_stable = 0 # number max of extremums fund. Used to remake the lists with the same number of points 
        nb_unstable = 0 # number max of extremums fund. Used to remake the lists with the same number of points 

        n_par = len(self.ko) - 1

        last_diff = [0 for _ in range(n_par * nb_pts ** (n_par - 1))]
        shape = [nb_pts for _ in range(n_par)]
        shape[0] = nb_pts + 1


        def get_inter_val(i_ko : int, pc : Number, xi : Number):
            # return self[i_ko].max_h * pc if not rotation else self[i_ko].max_phi * pc
            if xi <1e-15:
                return 1
            return min(xi, self[i_ko].max_h) * pc if not rotation else min(xi, self[i_ko].max_phi) * pc

        with Progress() as progress:
            
            n_loop = (nb_pts**(n_par) + nb_pts**(n_par - 1))
            
            task = progress.add_task("[cyan]Calculating bifurcation...", total=n_loop * len(x_vals), visible=verbose)


            
            for i_x, xi in enumerate(x_vals):
                #Principal loop to find the extremums of the energy function for a given total height or rotation xi
                last_energy = [np.nan for _ in range(nb_pts ** (n_par - 1))]
                last_y = [[] for _ in range(nb_pts ** (n_par - 1))]
                l_values = None
                for i in range(n_loop):
                    progress.update(task, advance=1)

                    indexs = list(np.unravel_index(i, shape))
                    values = [get_inter_val(i_ko, float(index) / nb_pts, xi) for i_ko, index in enumerate(indexs)]


                    
                    if sum(values) > xi:
                        continue

                    if indexs[0] < nb_pts:
                        energy, y = self.U_constrained_phi(xi, values) if rotation else self.U_constrained_h(xi, values)
                    else :
                        energy, y = 0, []


                    last_nrj_index = sum([indexs[j] * nb_pts**(j - 1) for j in range(1, n_par)]) # index of the last energy value in the list of last energy values, used to find the difference between the current energy and the last energy value for each tower 
                    if last_energy[last_nrj_index] is np.nan: #if the energy isn't initialized
                        last_energy[last_nrj_index] = energy
                        last_y[last_nrj_index] = y
                        for j in range(n_par):
                            if indexs[j] == 0:
                                last_diff[last_nrj_index + j * nb_pts**(n_par - 1)] = -1
                            else :
                                last_diff[last_nrj_index + j * nb_pts**(n_par - 1)] = energy - last_energy[last_nrj_index-nb_pts**(j-1)]
                    else :
                        # print(i, i_x)
                        diffs = [] 
                        start = False
                        passed = False
                        for j in range(n_par):
                            if indexs[j] == 0:
                                diffs.append(-1)
                                start = True
                            elif indexs[j] == nb_pts:
                                diffs.append(1)
                            else :
                                if j == 0:
                                    diffs.append(energy - last_energy[last_nrj_index])
                                else :
                                    diffs.append(energy - last_energy[last_nrj_index - nb_pts**(j-1)])
                        if not start:
                            if not diffs[0] * last_diff[last_nrj_index] > 0:
                                for j in range(1, n_par):
                                    next_diff = last_diff[last_nrj_index + j * nb_pts**(n_par - 1) + 1] if indexs[j] < nb_pts - 1 else 1 
                                    if next_diff * last_diff[last_nrj_index +  j * nb_pts**(n_par - 1)] > 0:
                                        break
                                else:
                                    passed = True
                        
                        if passed:

                            ext_indexs = indexs.copy()
                            ext_indexs[0] -= 1

                            center_values = [get_inter_val(i_ko, float(index) / nb_pts, xi) for i_ko, index in enumerate(ext_indexs)]

                            sign0 = last_diff[last_nrj_index]

                            for i in range(1, n_par):
                                sign = last_diff[last_nrj_index - i * nb_pts**(n_par - 1)]
                                if sign0 * sign < 0:
                                    break
                            else :
                                # vals = get_vals(ext_indexs, shape)
                                if exact:
                                    # if we want the exact value of the extremum, we use a minimization algorithm to find the exact value of h2 that gives the extremum of the energy function. We use the last value of h2 as the initial guess for the minimization algorithm
                                    
                                    bounds = [(center_values[i] - self.ko[i+1].max_h /nb_pts, center_values[i] + self.ko[i+1].max_h /nb_pts) for i in range(n_par)] if not rotation else [(center_values[i] - self.ko[i+1].max_phi /nb_pts, center_values[i] + self.ko[i+1].max_phi /nb_pts) for i in range(n_par)]
                                    cons = ({'type': 'ineq', 'fun': lambda x:  xi - sum(x)}, {'type': 'ineq', 'fun': lambda x:  self[0].max_h - xi + sum(x)})
                                    
                                    minim = minimize(lambda x : -np.sign(sign0) * (self.U_constrained_h(xi, x)[0] if not rotation else self.U_constrained_phi(xi, x)[0]),
                                                            center_values, bounds=bounds, constraints=cons, method="SLSQP", jac="2-point", tol=1e-20)
                                    interm = minim.x
                                    if rotation :
                                        extrem_pos = [Point((xi - sum(interm) * self[1].c), self[0].h(xi - sum(interm)))] + [Point(interm[i] * self[i+1].c, self[i+1].h(interm[i])) for i in range(n_par)]
                                    else :
                                        extrem_pos = [Point(self[0].phi(xi - sum(interm)) * self[0].c, xi - sum(interm))] + [Point(self[i+1].phi(interm[i]) * self[i+1].c, interm[i]) for i in range(n_par)]

                                    nrj_extrem = -np.sign(sign0) * minim.fun
                                    
                                else :
                                    if rotation :
                                        extrem_pos = [Point((xi - sum(center_values) * self[1].c), self[0].h(xi - sum(center_values)))] + [Point(center_values[i] * self[i+1].c, last_y[last_nrj_index][i]) for i in range(n_par)]
                                    else :
                                        extrem_pos = [Point(self[0].phi(xi - sum(center_values)) * self[0].c, xi - sum(center_values))] + [Point(last_y[last_nrj_index][i] * self[i+1].c, center_values[i]) for i in range(n_par)]
                                    # print(f"extrem_pos = {extrem_pos}")
                                    nrj_extrem = last_energy[last_nrj_index]

                                if sign0 > 0:
                                    extremums_pos_unstable[i_x].append(extrem_pos)
                                    energy_extremums_unstable[i_x].append(nrj_extrem)
                                    nb_unstable = max(nb_unstable, len(extremums_pos_unstable[i_x]))
                                else :
                                    extremums_pos_stable[i_x].append(extrem_pos)
                                    energy_extremums_stable[i_x].append(nrj_extrem)
                                    nb_stable = max(nb_stable, len(extremums_pos_stable[i_x]))
                                    # print(nb_stable, extremums_pos_stable[i_x])
                        
                        
                        for j in range(n_par):
                            last_diff[last_nrj_index + j * nb_pts**(n_par - 1)] = diffs[j]
                        
                        last_energy[last_nrj_index] = energy
                        last_y[last_nrj_index] = y


            # print(f"Found {nb_stable} stable extremums and {nb_unstable} unstable extremums for the bifurcation research")
            # print("Stable :", extremums_pos_stable)
            # print("Unstable :", extremums_pos_unstable)

            correct_pos_stable = []
            for i in range(nb_stable):
                # remake the list of extremums to have the same number of points, if there is not enough extremum, we duplicate the first one
                correct_pos_stable.append([(extremums_pos_stable[j][i] if len(extremums_pos_stable[j]) > i else correct_pos_stable[-1][j]) if len(extremums_pos_stable[j]) > 0 else [Point(np.nan, np.nan)] * len(self.ko) for j in range(len(extremums_pos_stable))])
                
                
                # if i %2 == 0:
                #     correct_pos_min.append([(extremums_pos_min[j][i] if len(extremums_pos_min[j]) > i else correct_pos_min[i-2][j]) if len(extremums_pos_min[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos_min))])
                #     pass
                # else:
                #     correct_pos_min.append([(extremums_pos_min[j][i] if len(extremums_pos_min[j]) > i else (correct_pos_min[i-2][j] if len(extremums_pos_min[j]) > 1 else [Point(np.nan, np.nan), Point(np.nan, np.nan)])) if len(extremums_pos_min[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos_min))])

            correct_pos_unstable = []
            for i in range(nb_unstable):
                correct_pos_unstable.append([(extremums_pos_unstable[j][i] if len(extremums_pos_unstable[j]) > i else correct_pos_unstable[-1][j]) if len(extremums_pos_unstable[j]) > 0 else [Point(np.nan, np.nan)] * len(self.ko) for j in range(len(extremums_pos_unstable))])


                # remake the list of extremums to have the same number of points, if there is not enough extremum, we duplicate the first one
                # if i %2 == 0:
                #     correct_pos_max.append([(extremums_pos_max[j][i] if len(extremums_pos_max[j]) > i else correct_pos_max[i-2][j]) if len(extremums_pos_max[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos_max))])
                # else:
                #     correct_pos_max.append([(extremums_pos_max[j][i] if len(extremums_pos_max[j]) > i else (correct_pos_max[i-2][j] if len(extremums_pos_max[j]) > 1 else [Point(np.nan, np.nan), Point(np.nan, np.nan)])) if len(extremums_pos_max[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos_max))])





        if save:
            if save_path == "":
                save_path = OUTPUT_PATH + "Assemblies_Bifurcations/" + self.name + "/"
            if not os.path.exists(save_path):
                os.makedirs(save_path)

            np.save(save_path + f"x_vals.npy", x_vals)
            np.save(save_path + f"unstable_pos_corrected.npy", correct_pos_unstable)
            np.save(save_path + f"stable_pos_corrected.npy", correct_pos_stable)
            print(f"Saved trans_h.npy, trans_extr_pos_corrected.npy in {save_path} ")

            
        return correct_pos_stable, correct_pos_unstable





    def bifurcation_research(self, x_vals : list[Number] | np.ndarray, rotation = False, exact : bool = True, nb_pts = 100, save = False, save_path = "", verbose=True) -> list[list[list[Point]]]:
        """
        Calculate the bifurcation of the assembly of ko for a given list of rotation phi, heights h or both. Its calculated based on a discretization of the height or rotation of the second tower.

        Parameters
        ----------
        x_vals : list[Number] | np.ndarray
            list of heights h or rotations phi for the bifurcation research, must be in the range of the minimum and maximum height or rotation of the assembly. If rotation is True, x_vals is considered as a list of rotations phi, otherwise it is considered as a list of heights h.
        rotation : bool, optional
            if True, the bifurcation research is done for a list of rotations phi, otherwise it is done for a list of heights h (default is False)
        exact : bool, optional
            if True, the exact value of the extremum is calculated using a minimization algorithm, if False, the last value of h2 and h1 is used (default is True)
        nb_pts : int, optional
            number of points to discretize the height of the second tower (default is 100)
        save : bool, optional
            if True, the bifurcation data points will be saved in a npy file in the specified path (default is False). Can be loaded using the :func:`TDKAssembly.load_bifurcations_points` function.
        save_path : str, optional
            path to the directory where the bifurcation data points will be saved (default is OUTPUT_PATH + "Assemblies_bifurcation/")
        verbose : bool, optional
            if True, the function will print the progress of the calculation (default is False)
            
        Returns
        -------
        list[list[list[Point]]]
            list of the paths of the movement, path is a list of the same length as h with each element being a list of points representing the position of each tower.
            Point is (phi, h) where phi is the angle of the tower and h is the height of the tower.
        
        Raises
        ------
        ValueError
            If the assembly is'nt composed of two ko, because the bifurcation translation is only implemented for two ko. Use movement_translation instead. 
        """
        # ---- initialisation ----

        if len(self.ko) != 2:
            raise ValueError("The bifurcation_translation function is only implemented for two ko, use movement_translation instead")
        
        #list of 2D points corresponding to the maximum of energy fn
        extremums_pos = [[] for _ in range(len(x_vals))]
        nb_extremums = 0 # number max of extremums fund. Used to remake the lists with the same number of points 

        intermediates_list = [np.array([]) for _ in range(len(x_vals))] # list of h2 values for each total height h, used to graph the energy function
        energy_list = [[] for _ in range(len(x_vals))] # list of energy values for each total height h, used to graph the energy function
        energy_extremums = [[] for _ in range(len(x_vals))] # list of energy values for each total height h, used to graph the energy function




        # ---- main loop ----
        last_y = []
        y = []

        
        with Progress() as progress:
            task = progress.add_task("[cyan]Calculating bifurcation...", total=len(x_vals), visible=verbose)
            # progress.console.print(f"Working on job #{job}") #for printing
            
            for i, xi in enumerate(x_vals):
                progress.update(task, advance=1)
                # intialisation of variables for the energy loop 
                last_sign = 1 # set to one because the function is going to +infinity at its extremums so first value - second value is normally positiv if it's not an extremum
                intermediate_values = np.linspace(0, min(self[1].max_h, xi), nb_pts) if not rotation else np.linspace(0, self[1].max_phi, nb_pts)
                intermediates_list[i] = intermediate_values
                last_energy = 0
                d_energy = 0

                intermediate_values = np.append(intermediate_values, [min(self[1].max_phi, xi)] if rotation else [min(self[1].max_h, xi)]) # add the last value of the intermediate to the list of intermediate_values to check if it's an extremum
                # loop to find for each total height hi the heights values that are extremums of the function
                for j, inter in enumerate(intermediate_values):

                    # calculation of the energy
                    last_y = y
                    energy, y = self.U_constrained_phi(xi, [inter]) if rotation else self.U_constrained_h(xi, [inter])
                    energy_list[i].append(energy)

                    # check if there is a change in sign of between two consecutives values. 
                    if j < len(intermediate_values) - 1:
                        d_energy = last_energy - energy
                    if (j > 0 and d_energy * last_sign < 0) or (j == len(intermediate_values) - 1 and d_energy > 0) : #and d_energy > 1e-6: # if the sign of the derivative of the energy function changes, we have found an extremum
                        if not exact:
                            # if we don't want the exact value of the extremum, we just take the last value of h2 and h1 and add it to the list of extremums
                            if rotation:
                                extremums_pos[i].append([Point((xi - intermediate_values[j-1] * self[1].c), last_y[0]), Point(intermediate_values[j-1] * self[1].c, last_y[1])])
                            else: 
                                extremums_pos[i].append([Point(last_y[0] * self[0].c, xi - intermediate_values[j-1]), Point(last_y[1] * self[1].c, intermediate_values[j-1])])
                            energy_extremums[i].append(energy_list[i][-2])
                        else:
                            # if we want the exact value of the extremum, we use a minimization algorithm to find the exact value of h2 that gives the extremum of the energy function. We use the last value of h2 as the initial guess for the minimization algorithm
                            l = len(extremums_pos[i])
                            cons = ({'type': 'ineq', 'fun': lambda x:  xi - sum(x)}, {'type': 'ineq', 'fun': lambda x:  self[0].max_h - xi + sum(x)})
                            bounds = [(intermediate_values[max(j-2, 0)], intermediate_values[min(j, len(intermediate_values) -1)])]
                            if bounds [0][0] > bounds[0][1]:
                                bounds[0] = bounds[0][::-1]
                            minim = minimize(lambda x : (1 - 2 * (l % 2)) * (self.U_constrained_h(xi, x)[0] if not rotation else self.U_constrained_phi(xi, x)[0]),
                                                    [intermediate_values[j-1]], bounds=bounds, constraints=cons, method="SLSQP", jac="2-point", tol=1e-12)
                            interm = minim.x[0]
                            if rotation :
                                extremums_pos[i].append([Point((xi - interm * self[1].c), self[0].h(xi - interm)), Point(interm * self[1].c, self[1].h(interm))])
                            else :
                                extremums_pos[i].append([Point(self[0].phi(xi - interm) * self[0].c, xi - interm), Point(self[1].phi(interm) * self[1].c, interm)])
                            energy_extremums[i].append((1 - 2 * (l % 2)) * minim.fun)


                        last_sign = - last_sign
                        if nb_extremums < len(extremums_pos[i]):
                            nb_extremums = len(extremums_pos[i])

                    last_energy = energy
        # print(extremums_pos)
        # ---- remake the lists of extremums to have the same number of points ----

        correct_pos_extrem = []
        for i in range(nb_extremums):
            # remake the list of extremums to have the same number of points, if there is not enough extremum, we duplicate the first one
            if i %2 == 0:
                correct_pos_extrem.append([(extremums_pos[j][i] if len(extremums_pos[j]) > i else correct_pos_extrem[i-2][j]) if len(extremums_pos[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos))])
            else:
                correct_pos_extrem.append([(extremums_pos[j][i] if len(extremums_pos[j]) > i else (correct_pos_extrem[i-2][j] if len(extremums_pos[j]) > 1 else [Point(np.nan, np.nan), Point(np.nan, np.nan)])) if len(extremums_pos[j]) > 0 else [Point(np.nan, np.nan), Point(np.nan, np.nan)] for j in range(len(extremums_pos))])
        if save:
            if save_path == "":
                save_path = OUTPUT_PATH + "Assemblies_Bifurcations/" + self.name + "/"
            if not os.path.exists(save_path):
                os.makedirs(save_path)

            np.save(save_path + f"trans_h.npy", x_vals)
            np.save(save_path + f"trans_extr_pos_corrected.npy", correct_pos_extrem)
            print(f"Saved trans_h.npy, trans_extr_pos_corrected.npy in {save_path} ")



        return correct_pos_extrem


    #TODO : Need to be redone
    def movement_rotation(self, phi, start_pos : list[Number] | None = None):
        """To be redone"""
        # phi = np.linspace(self.min_phi_stable() - deg2rad(10), self.max_phi_stable() + deg2rad(10), 100)
        sens = np.array([tower.c for tower in self.ko])
        # chiral_plus = sum(sens)
        # start = [tower.phi_1 if chiral else tower.phi_2 for tower, chiral in zip(self.ko, self.chiralities)]
        
        if start_pos is None:
            start_pos = [tower.phi_2 for tower in self.ko] * sens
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
            # phi_t = minimize(lambda x : self.U_simp_phi(phi_i, x), start, bounds=[(0, 2*np.pi)] * (len(self.ko) - 1)).x # graph_x_deriv=False, anim_graph=False, graph_limits=[0, np.pi]) 
            phi_t = min_search_grad(start, lambda x : self.U_constrained_phi(phi_i, x)) # graph_x_deriv=False, anim_graph=False, graph_limits=[0, np.pi]) 
            phi_t = [abs(phi_) % (2 * np.pi ) for phi_ in phi_t]
            start = phi_t * sens[1:]
            phi0 = abs(phi_i - np.sum(start)) % (2*np.pi)
            phis = [phi0] + phi_t
            # print("phis :", [rad2deg(phi) for phi in phis], 'phi_i :', rad2deg(phi_i), 'start :', [rad2deg(s) for s in start])
            hs = [tower.h(abs(phi)) for tower, phi in zip(self.ko, phis)]
            curve.append([phis, hs])

        
        return curve, ind


    def movement_rot_trans(self, positions : list[Point] | np.ndarray, start_pos : list[Point] | None = None) -> list[list[Point]]:
        """
        Search the height of each tower for each position of the movement, for a given phi and h movement.

        Parameters
        ----------
        positions : list[Point] | np.ndarray
            list of positions for the movement, each position is a list of 2 numbers, the first number is the angle phi and the second number is the height. The list must be the same size as the number of points in the movement
        start_pos : list[Point] | None
            list of the initial position of the ko for the optimization, if None, the fully extended position of each tower is used (default is None)
        
        Returns
        -------
        list[list[Point]]
            Path of the movement, path is a list of the same length as h with each element being a list of points representing the position of each tower.
            Point is (phi, h) where phi is the angle of the tower and h is the height of the tower.
        
        Raises
        ------
        ValueError
            If the length of start_pos is not equal to the number of ko, or if the sum of elements in start_pos is not in the range of h (or phi).

        """

        # ---------- initialisation ----------

        # initial position for the optimization, if not given as argument, we take the fully extended position for all the ko
        n_ko = len(self.ko)

        if start_pos is None or len(start_pos) != n_ko:
            start_pos = [Point(tower.phi_2 * tower.c, tower.h2) for tower in self.ko]
        
        
        if len(self.ko) == 1:
            raise ValueError("The movement3D_rot_trans function is not implemented for one tower, use movement_rotation or movement_translation instead")

        start = [x for p in start_pos[1:] for x in p.as_list()]

        # ------------- Loop to find the height of each tower for each position of the movement -------------
        curve = []
        for i in range(len(positions)):


            cons = ({'type': 'ineq', 'fun': lambda x:  positions[i].y - sum(x[1::2])})
            bounds = [(-np.pi, 0) if tower.c == -1 else (0, np.pi) for tower in self.ko[1:]] + [(0, tower.max_h) for tower in self.ko[1:]] 
            start = minimize(lambda x : self.U_constrained_phi_h(positions[i], [Point(x[j], x[j+1]) for j in range(0, len(x), 2)]), start, bounds=bounds, constraints=cons, method="SLSQP", jac="2-point").x

            point0 = Point(positions[i].x - np.sum(start[::2]), positions[i].y - np.sum(start[1::2]))
            points = [point0] + [Point(start[j], start[j+1]) for j in range(0, len(start), 2)]


            # we find the phi of each tower corresponding to the height found, and we add it to the curve
            curve.append(points)

        return curve
    

    # ------------------ Load the movement of the assembly from a file ------------------
    # ===============================================================================

    def load_bifurcations_points(self, x_path = "", correct_pos_stable_path = "", correct_pos_unstable_path = ""):
        """
        Load the bifurcation data from a file. The data is saved in a .npy file, and the path to the file is given as an argument. The data is returned as a dictionary.

        Parameters
        ----------
        x_path : str, optional
            path to the file containing the list of heights h or rotation varphi for the movement (default is "")
        correct_pos_stable_path : str, optional
            path to the file containing the list of extremums of the energy function for each total value x (default is "")
        correct_pos_unstable_path : str, optional
            path to the file containing the list of extremums of the energy function for each total value x (default is "")

        Returns
        -------
        tuple[list[Number], list[list[list[Point]]], list[list[list[Point]]]]
            1. list of values x for the movement
            2. list of stable positions of the energy function for each total value x
            2. list of unstable positions of the energy function for each total value x
        """
        if x_path == "":
            x_path = OUTPUT_PATH + f"Assemblies_Bifurcations/{self.name}/x_vals.npy"
        if correct_pos_stable_path == "":
            correct_pos_stable_path = OUTPUT_PATH + f"Assemblies_Bifurcations/{self.name}/stable_pos_corrected.npy"
        if correct_pos_unstable_path == "":
            correct_pos_unstable_path = OUTPUT_PATH + f"Assemblies_Bifurcations/{self.name}/unstable_pos_corrected.npy"

        x = list(np.load(x_path))

        correct_pos_stable = np.load(correct_pos_stable_path)
        correct_pos_stable = [[list([Point.from_list(correct_pos_stable[i][j][k]) for k in range(len(self.ko))]) for j in range(len(x))] for i in range(len(correct_pos_stable))]

        correct_pos_unstable = np.load(correct_pos_unstable_path)
        correct_pos_unstable = [[list([Point.from_list(correct_pos_unstable[i][j][k]) for k in range(len(self.ko))]) for j in range(len(x))] for i in range(len(correct_pos_unstable))]



        return x, correct_pos_stable, correct_pos_unstable

    





    # -------------------- Show the movement of the assembly --------------------
    # ===========================================================================


    def graph_bifurcations(self, x_vals, correct_pos_extrem, correct_pos_unstable : list[list[list[Point]]] = [], rotation = False, nb_pts_inter = 100, show_force = False, point_graph = False, save = False, graph_limits = {}, save_options = {}):
        """
        Graph the bifurcations of the assembly of ko for a given list of heights h and a list of extremums positions of the energy function for each total height h. The graph can be saved as a svg file.

        Parameters
        ----------
        x_vals : list[Number]
            list of heights or rotations for the movement
        correct_pos_extrem : list[list[list[Point]]]
            list of extremums positions of the energy function for each total height h or rotation phi
        correct_pos_unstable : list[list[list[Point]]], optional
            list of unstable extremums positions of the energy function for each total height h or rotation phi (default is [])
        rotation : bool, optional
            if True, the bifurcation research is done for a list of rotations phi, otherwise it is done for a list of heights h (default is False)
        nb_pts_inter : int, optional
            number of points to discretize the height or rotation of the second tower (default is 100)
        show_force : bool, optional
            if True, the force graph will be shown (default is False)
        point_graph : bool, optional
            if True, the energy graph will be a point graph instead of a line graph (default is False)
        save : bool, optional
            if True, the graph will be saved as a svg file (default is False)
        graph_limits : dict, optional
            dictionary containing the limits for the graph, with the following keys:
                - 'intermediate' : list[Number], list of two numbers, representing the limits of the height or rotation of the second tower axis
                - 'energy' : list[Number], list of two numbers, representing the limits of the energy axis
                - 'phi' : list[Number], list of two numbers, representing the limits of the angle phi axis
                - 'force' : list[Number], list of two numbers, representing the limits of the force axis
        save_options : dict, optional
            dictionary containing the options for saving the graph, with the following keys:
                - 'path' : str, path to the folder where the graph will be saved (default is "")
                - 'pos' : list[Number] | int | None, list of indices of the positions to save as svg files (default is None, which means that first position will be saved)
                - 'name' : str, name of the graph to save (default is "bifurcation_{asm.name}")
                - 'bifurcation' : int, index of the bifurcation to save (default is 1, which means that the first bifurcation will be saved)
        """

        # Define initial parameters
        ind_init = 0 
        bifurcation_index = save_options["bifurcation"] - 1 if "bifurcation" in save_options else 0

        if len(self.ko) > 3:
            raise ValueError("The graph_bifurcations function is only implemented for two or three ko, use show_tower_movement instead")

        # Create the figure and the line that we will manipulate
        subpplot_kg = {'3D': {'projection': '3d'}} if len(self.ko) == 2 else  {'3D': {'projection': '3d'}, 'bif' : {'projection': '3d'}}
        fig, axd = plt.subplot_mosaic(
            [
                ['bif', 'energy_h2', '3D'],
                ['slider', 'h2_h_tot', 'h_tot_phi_tot'],
                
            ],
            per_subplot_kw=subpplot_kg, # type: ignore
            width_ratios=[1, 4, 4],
            layout='constrained',
            figsize=(12, 10)
        ) # type: ignore

        # calculate the energy of the assembly for each height of the secon tower to reconstruct the graph for finding the extremmums
        # This energy will be calculated only when needed, to save time, because it can be long to calculate for each height of the second tower. The energy will be calculated only for the initial height of the assembly, and for the extremums of the energy function.
        energy = [[0.0] for _ in range(len(x_vals))]
        force = [[0.0] for _ in range(len(x_vals))]
        intermediates_values_list = []
        if rotation:
            intermediates_values_list = [np.linspace(0, rad2deg(self.ko[1].max_phi), nb_pts_inter) if self[1].c == 1 else np.linspace(-rad2deg(self.ko[1].max_phi), 0, nb_pts_inter)for _ in x_vals] if "intermediate" not in graph_limits else [np.linspace(rad2deg(graph_limits["intermediate"][0]), rad2deg(graph_limits["intermediate"][1]), nb_pts_inter) for _ in x_vals]
        else :
            intermediates_values_list = [np.linspace(0, min(self.ko[1].max_h, x_i), nb_pts_inter) for x_i in x_vals] if "intermediate" not in graph_limits else [np.linspace(max(0, graph_limits["intermediate"][0]), min(graph_limits["intermediate"][1], x_i), nb_pts_inter) for x_i in x_vals]



        energy[ind_init] = [self.U_constrained_phi(x_vals[ind_init], [deg2rad(inter)])[0] for inter in intermediates_values_list[ind_init]] if rotation else [self.U_constrained_h(x_vals[ind_init], [inter])[0] for inter in intermediates_values_list[ind_init]]
        if show_force:
            force[ind_init] = [self.dU_dphi_2(deg2rad(inter), x_vals[ind_init]) if x_vals[ind_init] != 0 else np.nan for inter in intermediates_values_list[ind_init]] if rotation else [self.dU_dh_2(inter, x_vals[ind_init]) if x_vals[ind_init] != 0 else np.nan for inter in intermediates_values_list[ind_init]]
        energy_extremums = [[self.U(correct_pos_extrem[i][j]) for j in range(len(x_vals))] for i in range(len(correct_pos_extrem))]

        # for i in range(len(energy[ind_init])) :
        #     print(f"{energy[ind_init][i]}, {intermediates_values_list[ind_init][i]}")
        # print([energy_extremums[i][ind_init] for i in range(len(correct_pos_extrem))])


        # get stable and unstable positions. Due to it's shape, always start with a stable position, so the even index of the extremums are stable and the odd index are unstable. The bifurcation index is removed from the list to be represented as a diamond
        stables_pos = even_odd_from_list(correct_pos_extrem, odd=False, rem_el=bifurcation_index)
        stable_energy = even_odd_from_list(energy_extremums, odd=False, rem_el=bifurcation_index)

        unstables_pos = even_odd_from_list(correct_pos_extrem, odd=True, rem_el=bifurcation_index)
        unstable_energy = even_odd_from_list(energy_extremums, odd=True, rem_el=bifurcation_index)
        
        # ax 1 with energy depending on the height of the second tower, and the extremums of the energy function
        line1_ax1, = axd['energy_h2'].plot(intermediates_values_list[ind_init], energy[ind_init], 'b.' if point_graph else 'b-') #principal line of the shape of the energy

        # points of the extremums
        line2_ax1, = axd['energy_h2'].plot([rad2deg(stables_pos[i][ind_init][1].x) if rotation else stables_pos[i][ind_init][1].y for i in range(len(stables_pos))], [stable_energy[i][ind_init] for i in range(len(stables_pos))], 'go')
        line3_ax1, = axd['energy_h2'].plot([rad2deg(unstables_pos[i][ind_init][1].x) if rotation else unstables_pos[i][ind_init][1].y for i in range(len(unstables_pos))], [unstable_energy[i][ind_init] for i in range(len(unstables_pos))], 'ro')
        line4_ax1, = axd['energy_h2'].plot([rad2deg(correct_pos_extrem[bifurcation_index][ind_init][1].x) if rotation else correct_pos_extrem[bifurcation_index][ind_init][1].y],[energy_extremums[bifurcation_index][ind_init]], 'rd' if bifurcation_index % 2 == 1 else 'gD')

        axd['energy_h2'].set_xlabel('Height of the second tower (h_2)' if not rotation else 'Rotation of the second tower (phi_2)')
        axd['energy_h2'].set_ylabel('Energy (U)')
        axd['energy_h2'].set_title(f'U({"phi_tot" if rotation else "h_tot"} = {rad2deg(x_vals[ind_init]) if rotation else x_vals[ind_init]:.2f}, {"phi_2" if rotation else "h_2"})')
        if "intermediate" in graph_limits:
            axd['energy_h2'].set_xlim(rad2deg(graph_limits["intermediate"][0]) if rotation else graph_limits["intermediate"][0], rad2deg(graph_limits["intermediate"][1]) if rotation else graph_limits["intermediate"][1])
        else:
            axd['energy_h2'].set_xlim(0, self[1].max_h) if not rotation else axd['energy_h2'].set_xlim(0, rad2deg(self[1].max_phi)) if self[1].c == 1 else axd['energy_h2'].set_xlim(-rad2deg(self[1].max_phi), 0)
        axd['energy_h2'].grid(True)
        if "energy" in graph_limits:
            axd['energy_h2'].set_ylim(graph_limits["energy"][0], graph_limits["energy"][1])
        else:
            axd['energy_h2'].set_ylim(min([x for y in energy_extremums for x in y if not np.isnan(x)]), max([x for y in energy_extremums for x in y if not np.isnan(x)]))

        # ax 2 with the extremums of the energy function depending on the height of the second tower, and the total height of the assembly
        # ax 4 with the extremums of the energy function depending on the total height of the assembly, and the total rotation of the assembly
        lines2_ax2 = []
        lines2_ax4 = []
        for i in range(len(correct_pos_extrem)):
            # show the extremums of the energy function depending on the height of the second tower, and the total height of the assembly
            if not show_force :
                line, = axd['h2_h_tot'].plot([correct_pos_extrem[i][j][1].y for j in range(len(x_vals))], x_vals, '.g' if i % 2 == 0 else '.r', markersize=2)
                lines2_ax2.append(line)
            line, = axd['h_tot_phi_tot'].plot([correct_pos_extrem[i][j][0].y + correct_pos_extrem[i][j][1].y for j in range(len(x_vals))], [rad2deg(correct_pos_extrem[i][j][0].x + correct_pos_extrem[i][j][1].x) for j in range(len(x_vals))], '.g' if i % 2 == 0 else '.r', markersize=2)
            lines2_ax4.append(line)

        if show_force:
            line, = axd['h2_h_tot'].plot(intermediates_values_list[ind_init], force[ind_init],'b-')
            lines2_ax2.append(line)


        extremums_pos_removed = remove_from_list(correct_pos_extrem, bifurcation_index)
        if not show_force :
            line1_ax2, = axd['h2_h_tot'].plot([extremums_pos_removed[i][ind_init][1].y for i in range(len(extremums_pos_removed))], [x_vals[ind_init]] * (len(correct_pos_extrem) - 1), 'bo')
            line2_ax2, = axd['h2_h_tot'].plot([correct_pos_extrem[bifurcation_index][ind_init][1].y], [x_vals[ind_init]], 'bD')
        else :
            line1_ax2, = axd['h2_h_tot'].plot(intermediates_values_list[ind_init], [x_vals[ind_init]] * len(intermediates_values_list[ind_init]), 'b-')
            line2_ax2, = axd['h2_h_tot'].plot([correct_pos_extrem[bifurcation_index][ind_init][1].y], [x_vals[ind_init]], 'bD')


        line1_ax4, = axd['h_tot_phi_tot'].plot([extremums_pos_removed[i][ind_init][1].y + extremums_pos_removed[i][ind_init][0].y for i in range(len(extremums_pos_removed))], [rad2deg(extremums_pos_removed[i][ind_init][1].x + extremums_pos_removed[i][ind_init][0].x) for i in range(len(extremums_pos_removed))], 'bo')
        line2_ax4, = axd['h_tot_phi_tot'].plot([correct_pos_extrem[bifurcation_index][ind_init][1].y + correct_pos_extrem[bifurcation_index][ind_init][0].y], [rad2deg(correct_pos_extrem[bifurcation_index][ind_init][1].x + correct_pos_extrem[bifurcation_index][ind_init][0].x)], 'bD')

        legend_elements = [Patch(facecolor='green', edgecolor=None, label='stable path'), Patch(facecolor='red', edgecolor=None, label='unstable path')]


        axd['h2_h_tot'].set_xlabel('height of the second tower')
        axd['h2_h_tot'].set_ylabel('total height of the assembly' if not show_force else f'Force (dU/d{"phi_2" if rotation else "h_2"})')
        axd['h2_h_tot'].set_title(f'h_tot depending on {"phi_2" if rotation else "h_2"}' if not show_force else f'Force (dU/d{"phi_2" if rotation else "h_2"}) depending on {"phi_2" if rotation else "h_2"}')
        axd['h2_h_tot'].grid(show_force)
        if "intermediate" in graph_limits:
            axd['h2_h_tot'].set_xlim(graph_limits["intermediate"][0], graph_limits["intermediate"][1])
        else:
            axd['h2_h_tot'].set_xlim(0, self[1].max_h)
        axd['h2_h_tot'].legend(handles=legend_elements, loc="upper left")
        if show_force:
            if "force" in graph_limits:
                axd['h2_h_tot'].set_ylim(graph_limits["force"][0], graph_limits["force"][1])
            else :
                axd['h2_h_tot'].set_ylim(-1, 1)


        axd['h_tot_phi_tot'].set_xlabel('total height of the assembly')
        axd['h_tot_phi_tot'].set_ylabel('total rotation of the assembly (deg)')
        axd['h_tot_phi_tot'].set_title(f'phi_tot depending on h_tot')
        axd['h_tot_phi_tot'].legend(handles=legend_elements, loc="upper left")
        axd['h_tot_phi_tot'].grid(True)
        if "phi" in graph_limits:
            axd['h_tot_phi_tot'].set_ylim(graph_limits["phi"][0], graph_limits["phi"][1])

        # Graph 3D

        # axd['3D'].set_projection('3d')

        axd['3D'].set_xlabel('X')
        axd['3D'].set_ylabel('Y')
        axd['3D'].set_zlabel('Z') # type: ignore

        axd['3D'].set(xlim3d=(-self.ko[0].r, self.ko[0].r), xlabel='X')
        axd['3D'].set(ylim3d=(-self.ko[0].r, self.ko[0].r), ylabel='Y')
        axd['3D'].set(zlim3d=(0, self.max_height_stable() * 1.1), zlabel='Z')
        axd['3D'].set_xticks(np.linspace(-self.ko[0].r, self.ko[0].r, 5))
        axd['3D'].set_yticks(np.linspace(-self.ko[0].r, self.ko[0].r, 5))
        axd['3D'].set_aspect('equal')

        legend_elements = [Patch(facecolor=self.ko[i].color, edgecolor=None, label=f'Tower {i+1}') for i in range(len(self.ko))]
        axd['3D'].legend(handles=legend_elements, loc="upper left")

        poly_collections = []

        # Make a horizontal slider to control the total height shown.
        # ax_tot_height = fig.add_axes((0.25, 0.1, 0.65, 0.03))
        height_slider = Slider(
            ax=axd['slider'],
            label='total height',
            valmin=0,
            valmax=len(x_vals)-1,
            valinit=ind_init,
            valstep=1,
            orientation='vertical',
        )

        # The function to be called anytime a slider's value changes
        def update(val):
            ind = int(val)
            # ind = int(height_slider.val)
            line1_ax1.set_xdata(intermediates_values_list[ind])
            if energy[ind][0] == 0:
                energy[ind] = [self.U_constrained_phi(x_vals[ind], [deg2rad(h2)])[0] for h2 in intermediates_values_list[ind]] if rotation else [self.U_constrained_h(x_vals[ind], [h2])[0] for h2 in intermediates_values_list[ind]]
                # energy[ind] = energy_list[ind]
            line1_ax1.set_ydata(energy[ind])

            stables_pos = even_odd_from_list(correct_pos_extrem, odd=False, rem_el=bifurcation_index)
            stable_energy = even_odd_from_list(energy_extremums, odd=False, rem_el=bifurcation_index)
            
            unstables_pos = even_odd_from_list(correct_pos_extrem, odd=True, rem_el=bifurcation_index)
            unstable_energy = even_odd_from_list(energy_extremums, odd=True, rem_el=bifurcation_index)

            line2_ax1.set_xdata([rad2deg(stables_pos[i][ind][1].x) if rotation else stables_pos[i][ind][1].y for i in range(len(stables_pos))])
            line2_ax1.set_ydata([stable_energy[i][ind] for i in range(len(stables_pos))])
            line3_ax1.set_xdata([rad2deg(unstables_pos[i][ind][1].x) if rotation else unstables_pos[i][ind][1].y for i in range(len(unstables_pos))])
            line3_ax1.set_ydata([unstable_energy[i][ind] for i in range(len(unstables_pos))])

            if show_force:
                if force[ind][0] == 0:
                    force[ind] = [self.dU_dh_2(h2, x_vals[ind]) for h2 in intermediates_values_list[ind]] if not rotation else [self.dU_dphi_2(deg2rad(h2), x_vals[ind]) for h2 in intermediates_values_list[ind]]
                lines2_ax2[-1].set_xdata(rad2deg(intermediates_values_list[ind]) if rotation else intermediates_values_list[ind])
                lines2_ax2[-1].set_ydata(force[ind])


            axd['energy_h2'].set_title(f'U({"phi_tot" if rotation else "h_tot"} = {rad2deg(x_vals[ind]) if rotation else x_vals[ind]:.2f}, {"phi_2" if rotation else "h_2"})')

            line4_ax1.set_xdata([rad2deg(correct_pos_extrem[bifurcation_index][ind][1].x) if rotation else correct_pos_extrem[bifurcation_index][ind][1].y])
            line4_ax1.set_ydata([energy_extremums[bifurcation_index][ind]])
            line4_ax1.set_color('red' if bifurcation_index % 2 == 1 else 'green')


            removed_ext_pos = remove_from_list(correct_pos_extrem, bifurcation_index)
            if not show_force:
                line1_ax2.set_xdata([removed_ext_pos_i[ind][1].y for removed_ext_pos_i in removed_ext_pos])
                line1_ax2.set_ydata([x_vals[ind]] * (len(correct_pos_extrem) - 1))
                line2_ax2.set_xdata([rad2deg(correct_pos_extrem[bifurcation_index][ind][1].x) if rotation else correct_pos_extrem[bifurcation_index][ind][1].y])
                line2_ax2.set_ydata([x_vals[ind]])

            line1_ax4.set_xdata([removed_ext_pos_i[ind][1].y + removed_ext_pos_i[ind][0].y for removed_ext_pos_i in removed_ext_pos])
            line1_ax4.set_ydata([rad2deg(removed_ext_pos_i[ind][1].x + removed_ext_pos_i[ind][0].x) for removed_ext_pos_i in removed_ext_pos])
            line2_ax4.set_xdata([correct_pos_extrem[bifurcation_index][ind][1].y + correct_pos_extrem[bifurcation_index][ind][0].y])
            line2_ax4.set_ydata([rad2deg(correct_pos_extrem[bifurcation_index][ind][1].x + correct_pos_extrem[bifurcation_index][ind][0].x)])

            height_slider.valtext.set_text(f"{ind} : {x_vals[ind]:.2f}")
            
            ## --- 3D animation --- ##

            # Clear previous collections
            for poly in poly_collections:
                poly.remove()
            poly_collections.clear()
        
            # Get new polygon data for current frame
            current_pos = correct_pos_extrem[bifurcation_index][ind]
            polygon_data = self.polygons_from_pos(current_pos)
        
            # Create and add new polygons
            for i, polygon in enumerate(polygon_data):
                poly = Poly3DCollection(polygon, alpha=0.5, linewidths=1, edgecolors='k')
                poly.set_edgecolor('0')
                poly.set_facecolor(self.ko[i].color)
                axd['3D'].add_collection3d(poly) # type: ignore
                poly_collections.append(poly)

            fig.canvas.draw_idle()


        # register the update function with each slider
        height_slider.on_changed(update)
        if not save:
            update(ind_init)

        # ax_rbuttons = fig.add_axes((0.01, 0.1, 0.1, 0.8))
        axd['bif'].set_title('Bifurcation')
        buttons = RadioButtons(axd['bif'], labels=[f"{i+1}" for i in range(len(correct_pos_extrem))], active=bifurcation_index)

        def bifurcation_update(label):
            nonlocal bifurcation_index
            bifurcation_index = int(label) - 1
            for i, line in enumerate(lines2_ax2):
                # line.set_linestyle('-' if i == bifurcation_index else ':')
                # line.set_marker('*' if i == bifurcation_index else '.')
                line.set_markersize(5 if i == bifurcation_index else 2)
            for i, line in enumerate(lines2_ax4):
                # line.set_marker('*' if i == bifurcation_index else '.')
                line.set_markersize(5 if i == bifurcation_index else 2)
                # line.set_linestyle('-' if i == bifurcation_index else ':')

            update(height_slider.val)
            fig.canvas.draw_idle()

        buttons.on_clicked(bifurcation_update)

        if not save:
            bifurcation_update(f"{bifurcation_index + 1}")

        if save:
            save_path = save_options["path"] if "path" in save_options else ""
            save_name = save_options["name"] if "name" in save_options else f"bifurcation_{self.name}"

            if save_path == "":
                save_path = OUTPUT_PATH + "/bifurcations/"
            elif save_path[-1] != "\\" and save_path[-1] != "/":
                save_path += "/"
            if "pos" in save_options:
                pos_to_save = save_options["pos"]
                if isinstance(pos_to_save, int):
                    pos_to_save = [pos_to_save]
                save_path += f"{save_name}_graphs/"
                if not os.path.exists(save_path):
                    os.makedirs(save_path)
                for pos in pos_to_save:
                    update(pos)
                    print(f"Saving graph for position {pos}...")
                    plt.savefig(save_path + f"{save_name}_pos_{pos}.svg")
                    print(f"Saved graph to {save_path + f'{save_name}_pos_{pos}.svg'}")
            else :
                plt.savefig(save_path + f"{save_name}.svg")
                print(f"Saved graph to {save_path + f'{save_name}.svg'}")
            plt.close()
            plt.clf()

        else:
            plt.show()

        return correct_pos_extrem


    def show_tower_movement(self, x_ax : list[Number] | np.ndarray , curve : list[list[Point]] | list[list[list[Point]]], curve_unstable : list[list[list[Point]]] |None = None,  limit_pts : list[Number] |list[int] | None = None, dynamic="animation", rotation=True, camera_pos_3D = [45, 0, 5], height3Dgraph = 2, show_stability = False, show_arrows = False, show_all_bifurcation=False, save=False, verbose = False, graph_options={"hue":200, "c_value":1, "marker_size":5}, save_options = {"path" : "", "name":"", "dpi":100, "time":10, "num_bifurcation":1}, **organisation):
        """ 
            Show the graphs corresponding to the movement of the ko
    
            Parameters
            ----------
            x_ax : list[Number]
                list of the x axis values corresponding to the curve points, must be the same size as the number of points in the curve
            curve : list[list[Point]] | list[list[list[Point]]]
                Path of the movement, path is a list of the same length as h with each element being a list of points representing the position of each tower.
                Point is (phi, h) where phi is the angle of the tower and h is the height of the tower. If wanted to show bifurcation, curve is a list of list of list of points, where the first list is the list of bifurcations, the second list is the list of points for each bifurcation, and the third list is the list of points for each tower.
            curve_unstable : list[list[list[Point]]] | None, optional
                Path of the movement for the unstable positions, path is a list of the same length as h with each element being a list of points representing the position of each tower.
            limit_pts : list[Number] |list[int] | None, optional
                list of the x axis values used to create the x axis when using multi_point_linspace
            dynamic : str, optional
                if "animation", the graphs are animated, if "", the graphs are static, if "slider" the animation is controlled with a slider (default is "animation")
            rotation : bool, optional
                if True, the x axis is the total angle of the ko, if False, the x axis is the total height of the ko (default is True)
            camera_pos_3D : list[Number], optional
                list of 3 numbers corresponding to the position of the camera for the 3D graph, the first number is the azimuthal angle, the second number is the elevation angle, and the third number is the distance from the origin (default is [45, 0, 5])
            height3Dgraph : float, optional
                height of the 3D graph in the figure (default is 2)
            show_stability : bool, optional
                if True, the stability of the system is shown on the energy graph (default is False)
            show_arrows : bool, optional
                if True, the arrows showing the direction of the movement are shown on the energy graph (default is False)
            save : bool, optional
                if True, the graphs are saved in the path given in the path parameter (default is False)
            graph_options : dict, optional
                dict of the options for the drawing of the graphs, the keys are the options and the values are the values of the options, possible options are :
                - hue (float) : hue of the color of the graphs, must be in [0, 360] (default is 200)  
                - c_value (float) : value of the color of the graphs, must be in [0, 1] (default is 1)      
                - marker_size (int) : size of markers 
            save_options : dict, optional
                dict of the options for saving the graphs, the keys are the options and the values are the values of the options, possible options are :
                - path (str) : path where the graphs are saved, if save is True (default is "")
                - name (str) : name of the file where the graphs are saved, if save is True (default is "")
                - dpi (int) : dpi of the figure (default is 100)
                - time (float) : time of the animation in seconds (default is 10)
                - num_bifurcation (int) : number of the shown bifurcation, if the curve is a list of list of list of points (default is 1)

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
                If the number of points in the curve is not equal to the number of ko

            Example
            -------
            >>>     
        """

        bifurcation = False
        bifurcation_index = save_options["num_bifurcation"] - 1 if "num_bifurcation" in save_options else 0
        bifurcation_curves = []

        hue = graph_options["hue"] if "hue" in graph_options else 200
        c_value = graph_options["c_value"] if "c_value" in graph_options else 1
        marker_size = graph_options["marker_size"] if "marker_size" in graph_options else 5

        if len(curve) != len(x_ax):
            if len(curve[0]) == len(x_ax):
                bifurcation = True
                bifurcation_curves = curve
                curve = curve[0] # type: ignore
            else :
                raise ValueError("The number of points in the curve must be equal to the number of points in the x axis")
        if len(curve[0]) != len(self.ko) and not bifurcation or len(curve[0]) != len(self.ko) and bifurcation:
            raise ValueError(f"The number of points in the curve must be equal to the number of ko, the number of ko is {len(self.ko)} and the number of points in the curve is {len(curve[0]) if not bifurcation else len(curve[0])}, bifurcation is {bifurcation}")

        show_all_bifurcation = show_all_bifurcation and bifurcation
        unstable_bif = curve_unstable is not None and bifurcation 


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
        # sens for the movement of the ko, if chiral, the movement is inverted
        sens = np.array([tower.c for tower in self.ko])

        # color values for the graphs, if limit_pts is not None, the color values are calculated to have a gradient between 0.6 and 1, otherwise, the color values are all equal to c_value
        if limit_pts is not None:
            color_values = [0.6 + 0.4 *i / (len(limit_pts) - 2) for i in range(len(limit_pts) - 1)]
        else :
            color_values = [c_value]

        # labels for the x axis, if rotation, the x axis is the total angle of the ko, otherwise, the x axis is the total height of the ko
        x_label = r"$\varphi_{tot}$ (deg)" if rotation else r"$h_{tot}$ (mm)"
        x_ax = rad2deg(np.array(x_ax)) if rotation else np.array(x_ax)

        # informations for the graphs, the function is the function to calculate the y values of the graph, if multi_line is True, the function returns a list of functions, one for each line of the graph, otherwise, the function returns a single function for the whole graph
        graph_infos = {
            "energy" : {
                "ylabel" : r"$U_{tot,\varphi}$" if rotation else r"$U_{tot,h}$", 
                "title" : "Energy of the system", 
                "function" : lambda p : self.U(p), 
                "multi_line" : False, 
                "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], 
                "arrows" : True
                },
            
            "kinematic" : {
                "ylabel" : r"$\varphi_{tot}$ (deg)" if not rotation else r"$h_{tot}$ (mm)", 
                "title" : f"Relation {"$h_{tot}(\\varphi_{tot})$" if rotation else "$\\varphi_{tot}(h_{tot})$"} of the system", 
                "function" : lambda p : Point.sum(p).y if rotation else rad2deg(Point.sum(p).x), 
                "multi_line" : False, 
                "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], 
                "arrows" : True
                },

            "force" : {
                "ylabel" : r"$\frac{dU}{d\varphi}(\varphi)$" if rotation else r"$\frac{dU}{dh}(h)$", 
                "title" : "Force of the system", 
                "function" : lambda p : self.dU_dphi(p) if rotation else self.dU_dh([p_i.y for p_i in p]), 
                "multi_line" : False, 
                "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], 
                "arrows" : True
                },

            "stiffness" : {
                "ylabel" : r"$\frac{d^2U}{dh^2}(\varphi, h_{num}(\varphi))$" if rotation else r"$\frac{d^2U}{dh^2}(h)$", 
                "title" : "Stiffness of the system", 
                "function" : lambda p : self.d2U_dphi2([p_i.x for p_i in p] * sens, [p_i.y for p_i in p]) if rotation else self.d2U_dh2(p), 
                "multi_line" : False, 
                "colors": [hsv_to_hex(hue/360, 1, color_value) for color_value in color_values], 
                "arrows" : True
                },

            "angle" : {
                "ylabel" : r"$\varphi$ (deg)", 
                "title" : "Angle of the ko", 
                "function" : [(lambda i : (lambda p : abs(rad2deg(p[i].x))))(j) for j in range(len(self.ko))] , 
                "multi_line" : True, 
                "colors": [[hsv_to_hex(hex_to_hsv(tower.color)[0], 1, color_value) for color_value in color_values] for tower in self.ko], 
                "arrows" : False
                },

            "height" : {
                "ylabel" : r"$h$ (mm)", 
                "title" : "Height of the ko", 
                "function" : [(lambda i : (lambda p : p[i].y))(j) for j in range(len(self.ko))] , 
                "multi_line" : True, 
                "colors": [[hsv_to_hex(hex_to_hsv(tower.color)[0], 1, color_value) for color_value in color_values] for tower in self.ko], 
                "arrows" : False
                },
        }

        # the graph with the 3D represtation of the assembly is treated separately
        assemb3D = "assemb3D" in graphs
        if assemb3D:
            graphs = [graph for graph in graphs if graph != "assemb3D"]

        points = {}
        lines = [{} for _ in range(len(limit_pts) - 1)] if limit_pts is not None else [{}]

        # create the figure with the right size according to the number of graphs to show
        if "dpi" in save_options:
            dpi = save_options["dpi"]
        else :
            dpi = 100

        fig = plt.figure(figsize=(ncol * 5, min(nrow * 4, 12)), dpi=dpi)
        if bifurcation:
            fig.subplots_adjust(bottom=0.1)
        if dynamic == "slider":
            fig.subplots_adjust(left=0.1)

        # calculate the stability points by finding the points where the force changes sign, they are shown on the graphs with a red cross
        stability_points = [] if not bifurcation else [[] for _ in range(len(bifurcation_curves))]
        if show_stability:
            force_fun = lambda p : self.dU_dphi(p) if rotation else self.dU_dh([p_i.y for p_i in p])
            curves = bifurcation_curves if bifurcation else [curve]
            for bif_index, curve in enumerate(curves): # type: ignore
                F_curve = [force_fun(curve[i]) for i in range(len(x_ax))]
                previous_val = F_curve[0]
                for i in range(1, len(F_curve)):
                    current_val = F_curve[i]
                    p1 = curve[i-1]
                    p2 = curve[i]
                    sp1 = Point.sum(p1)
                    sp2 = Point.sum(p2)
                    h_change = sp2.y - sp1.y
                    if current_val * previous_val < 0 and current_val * h_change > previous_val * h_change:
                        pc = previous_val / (previous_val - current_val)
                        p_stable = []

                        for j in range(len(self.ko)):
                            p_stable.append(p1[j] + (p2[j] - p1[j]) * pc) #type: ignore
                        if bifurcation:
                            stability_points[bif_index].append(p_stable)
                        else:
                            stability_points.append(p_stable)
                    previous_val = current_val

            if verbose:
                for stab_points in stability_points:
                    print(f"Stability points found: {stab_points}")
                    tots = [Point.sum(p) for p in stab_points]
                    print(f"Total points: {tots}")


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
            
            ax_3D.set(xlim3d=(-self.ko[0].r, self.ko[0].r), xlabel='X')
            ax_3D.set(ylim3d=(-self.ko[0].r, self.ko[0].r), ylabel='Y')
            ax_3D.set(zlim3d=(0, self.max_height_stable() * 1.1), zlabel='Z')
            ax_3D.set_xticks(np.linspace(-self.ko[0].r, self.ko[0].r, 5))
            ax_3D.set_yticks(np.linspace(-self.ko[0].r, self.ko[0].r, 5))
            ax_3D.set_aspect('equal')

            legend_elements = [Patch(facecolor=self.ko[i].color, edgecolor=None, label=f'Tower {i+1}') for i in range(len(self.ko))]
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

        # list extremums for each graph, to keep track of the maximum and minimum values of the y axis for each graph, to set the limits of the y axis at the end
        extremums = {graph : [-np.inf, np.inf] for graph in graphs}

        def plot_graph(x, graph, curve, label, tower_index = -1, curve_index = 0, segment_index = 0, bifurcation_index = 0, markers = False):
            s_part = 0.5
            if tower_index == -1:
                y = [graph_infos[graph]["function"](curve[curve_index + i]) for i in range(len(x))]
                line,  = axes[graph].plot(x, y, 
                                        color=graph_infos[graph]["colors"][segment_index] if not show_all_bifurcation else hex_change_saturation(graph_infos[graph]["colors"][segment_index], 1 - (bifurcation_index % 2) * s_part), 
                                        label=label, 
                                        linestyle=("--" if bifurcation_index % 2 == 1 else "-") if not markers else "None",
                                        marker=("+" if bifurcation_index % 2 == 1 else ".") if markers else None)

            else :
                y = [graph_infos[graph]["function"][tower_index](curve[curve_index + i]) for i in range(len(x))]
                line,  = axes[graph].plot(x, y, 
                                        color=graph_infos[graph]["colors"][tower_index][segment_index] if not show_all_bifurcation else hex_change_saturation(graph_infos[graph]["colors"][tower_index][segment_index], 1 - (bifurcation_index % 2) * s_part), 
                                        label=label, 
                                        linestyle=("--" if bifurcation_index % 2 == 1 else "-") if not markers else "None", 
                                        marker=("+" if bifurcation_index % 2 == 1 else ".") if markers else None)

            if markers:
                line.set_markersize(marker_size)
            max_y = max([y_i for y_i in y if not np.isnan(y_i) and not np.isinf(y_i)])
            min_y = min([y_i for y_i in y if not np.isnan(y_i) and not np.isinf(y_i)])
            if max_y > extremums[graph][0]:
                extremums[graph][0] = max_y
            if min_y < extremums[graph][1]:
                extremums[graph][1] = min_y

            if graph_infos[graph]["arrows"] and show_arrows and (not bifurcation or show_all_bifurcation):
                add_arrow_to_line2D(axes[graph], line, arrow_locs=np.linspace(0, 1, int(10 * len(x) / len(x_ax))), arrowsize=1.5)

            return line


        if limit_pts is not None:
            # keep segment number
            ind_s = 0
            ind_s_prec = 0

            for i in range(len(limit_pts) - 1):
                ind_s_prec = ind_s
                # find the index of the x_ax that is equal to the limit point, and keep all the points between the two limit points
                x = [x_ax[ind_s]] 
                while x[-1] != limit_pts[i+1] :
                    ind_s += 1
                    x.append(x_ax[ind_s])

                x = rad2deg(np.array(x)) if rotation else np.array(x)
                label = f"$\\varphi$ from {str(int(rad2deg(limit_pts[i])))}° to {str(int(rad2deg(limit_pts[i+1])))}°" if rotation else f"$h$ from {str(int(limit_pts[i]*100)/100)} to {str(int(limit_pts[i + 1]*100)/100)}"

                for graph in graphs:
                    if graph_infos[graph]["multi_line"]:
                        lines[i][graph] = []
                        for j in range(len(self.ko)):
                            if show_all_bifurcation:
                                lines[0][graph].append([])
                                for bif_ind, bif_curve in enumerate(bifurcation_curves):
                                    line = plot_graph(x, graph, bif_curve, (label + f" - Tower {j+1} {"- Bif stable" if unstable_bif else ""}") if bif_ind == 0 else "", j, ind_s_prec, i, 0, markers=True)
                                    lines[0][graph][j].append(line)
                                if curve_unstable is not None and unstable_bif:
                                    for bif_ind, bif_curve in enumerate(curve_unstable):
                                        line = plot_graph(x, graph, bif_curve, (label + f" - Tower {j+1} - Bif unstables") if bif_ind == 0 else "", j, ind_s_prec, i, 1, markers=True)
                                        lines[0][graph][j].append(line)

                            else :
                                lines[i][graph].append(plot_graph(x, graph, curve, label + f" - Tower {j+1}", j, ind_s_prec, i))
                    else :
                        if show_all_bifurcation:
                            lines[0][graph] = []
                            for bif_ind, bif_curve in enumerate(bifurcation_curves):
                                line = plot_graph(x, graph, bif_curve, (label + (" - Bif stable" if unstable_bif else "")) if bif_ind == 0 else "", curve_index=ind_s_prec, segment_index=i, bifurcation_index=0, markers=True)
                                lines[0][graph].append(line)
                            if curve_unstable is not None and unstable_bif:
                                for bif_ind, bif_curve in enumerate(curve_unstable):
                                    line = plot_graph(x, graph, bif_curve, (label + " - Bif unstable") if bif_ind == 0 else "", curve_index=ind_s_prec, segment_index=i, bifurcation_index=1, markers=True)
                                    lines[0][graph].append(line)
                        else :
                            lines[i][graph] = plot_graph(x, graph, curve, label, curve_index=ind_s_prec, segment_index=i)
        else :
            for k, graph in enumerate(graphs):
                if graph_infos[graph]["multi_line"]:
                    lines[0][graph] = []
                    for j in range(len(self.ko)):
                        if show_all_bifurcation:
                            lines[0][graph].append([])
                            for bif_ind, bif_curve in enumerate(bifurcation_curves):
                                line = plot_graph(x_ax, graph, bif_curve, (f"Tower {j+1} {"- Bif stable" if unstable_bif else ""}") if bif_ind == 0 else "", j, bifurcation_index=0, markers=True)
                                lines[0][graph][j].append(line)
                            if curve_unstable is not None and unstable_bif:
                                for bif_ind, bif_curve in enumerate(curve_unstable):
                                    line = plot_graph(x_ax, graph, bif_curve, (f"Tower {j+1} - Bif unstable") if bif_ind == 0 else "", j, bifurcation_index=1, markers=True)
                                    lines[0][graph][j].append(line)
                        else :
                            lines[0][graph].append(plot_graph(x_ax, graph, curve, f"Tower {j+1}", j)  )                      
                else :
                    if show_all_bifurcation:
                        lines[0][graph]= []
                        for bif_ind, bif_curve in enumerate(bifurcation_curves):
                            line = plot_graph(x_ax, graph, bif_curve, ("Bif stable" if unstable_bif else "") if bif_ind == 0 else "", bifurcation_index=0, markers=True)
                            lines[0][graph].append(line)
                        if curve_unstable is not None and unstable_bif:
                            for bif_ind, bif_curve in enumerate(curve_unstable):
                                line = plot_graph(x_ax, graph, bif_curve, (f"Bif unstable") if bif_ind == 0 else "", bifurcation_index=1, markers=True)
                                lines[0][graph].append(line)
                    else :
                        lines[0][graph] = plot_graph(x_ax, graph, curve, graph)
                

        for graph in graphs:
            if show_stability:
                if show_all_bifurcation:
                    for bif_ind, bif_curve in enumerate(bifurcation_curves):
                        nb_lines = 1
                        if graph_infos[graph]["multi_line"]:
                            nb_lines = len(self.ko)
                            y = [graph_infos[graph]["function"][i](stability_points[bif_ind][j]) for i in range(len(self.ko)) for j in range(len(stability_points[bif_ind]))]
                        else :
                            y = [graph_infos[graph]["function"](stability_points[bif_ind][i]) for i in range(len(stability_points[bif_ind]))]
                        x = [Point.sum(stability_points[bif_ind][i]).x if rotation else Point.sum(stability_points[bif_ind][i]).y for i in range(len(stability_points[bif_ind]))] * nb_lines
                        axes[graph].plot(x, y, "kx", label=f"Stability points" if bif_ind == 0 else "")
                else :
                    s_points = stability_points if not bifurcation else stability_points[bifurcation_index]
                    nb_lines = 1
                    if graph_infos[graph]["multi_line"]:
                        nb_lines = len(self.ko)
                        y = [graph_infos[graph]["function"][i](s_points[j]) for i in range(len(self.ko)) for j in range(len(s_points))]
                    else :
                        y = [graph_infos[graph]["function"](s_points[i]) for i in range(len(s_points))]
                    
                    x = [Point.sum(s_points[i]).x if rotation else Point.sum(s_points[i]).y for i in range(len(s_points))] * nb_lines
                    axes[graph].plot(x, y, "kx", label="Stability points")

            if y_lims[graph] is not None:
                axes[graph].set_ylim(y_lims[graph][0], y_lims[graph][1])
            else :
                if extremums[graph][0] == np.inf or np.isnan(extremums[graph][0]) or extremums[graph][0] == -np.inf:
                    extremums[graph][0] = 1000
                if extremums[graph][1] == -np.inf or np.isnan(extremums[graph][1]) or extremums[graph][1] == np.inf:
                    extremums[graph][1] = -1000
                diff = (extremums[graph][0] - extremums[graph][1]) * margin_pc
                axes[graph].set_ylim(extremums[graph][1] - diff, extremums[graph][0] + diff)

            # Create the point that will follow the movement of the ko on the graph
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
                    poly.set_facecolor(self.ko[i].color)
                    ax_3D.add_collection3d(poly) # type: ignore
                    poly_collections.append(poly)
            
            animated_points = []
            # ========= 2D animation of the energy and height graphs =========

            # Update the point position in the energy graph

            for graph in graphs:
                if graph != "assemb3D":
                    if graph_infos[graph]["multi_line"]:
                        points[graph].set_data([x_ax[frame]] * len(self.ko), [graph_infos[graph]["function"][i](curve[frame]) for i in range(len(self.ko))])  
                    else :
                        points[graph].set_data([x_ax[frame]], [graph_infos[graph]["function"](curve[frame])])  # type: ignore
                        animated_points.append(points[graph])

            return poly_collections + animated_points

        if dynamic == "slider":
            slider_ax = fig.add_axes((0.01, 0.1, 0.03, 0.8))
            slider = Slider(slider_ax, 'Frame', 0, len(curve) - 1, valinit=0, valstep=1, orientation="vertical")

            def update_slider(val):
                frame = int(slider.val)
                animate(frame)
                fig.canvas.draw_idle()

            update_slider(0)
            slider.on_changed(update_slider)


        if bifurcation:
            nb_bifurcations = len(bifurcation_curves)
            ax_buttons = fig.add_axes((0.1, 0.01, 0.8, 0.03))
            buttons = RadioButtons(ax_buttons, labels=[f"Bif {i+1}" for i in range(nb_bifurcations)], active=bifurcation_index, layout="horizontal")

            def update_bifurcation(label):
                nonlocal curve
                curve = bifurcation_curves[buttons.index_selected] # type: ignore
                if dynamic == "slider":
                    update_slider(0)
                if show_all_bifurcation:
                    for graph in graphs:
                        if graph_infos[graph]["multi_line"]:
                            for j in range(len(self.ko)):
                                for bif_ind, _ in enumerate(bifurcation_curves):
                                    # lines[0][graph][j][bif_ind].set_marker(".")
                                    lines[0][graph][j][bif_ind].set_markersize(marker_size)

                                # lines[0][graph][j][buttons.index_selected].set_marker("*")
                                lines[0][graph][j][buttons.index_selected].set_markersize(marker_size+2)
                        else :
                            for bif_ind, _ in enumerate(bifurcation_curves):
                                # lines[0][graph][bif_ind].set_marker(".")
                                lines[0][graph][bif_ind].set_markersize(marker_size)
                            # lines[0][graph][buttons.index_selected].set_marker("*")
                            lines[0][graph][buttons.index_selected].set_markersize(marker_size+2)
                    return 
                for k, graph in enumerate(graphs):
                    if limit_pts is not None:
                        ind_s = 0
                        extremums = [[-np.inf, np.inf] for _ in range(len(graphs))]


                        for i in range(len(limit_pts) - 1):
                            ind_s_prec = ind_s
                            x = [x_ax[ind_s]] 
                            while x[-1] != limit_pts[i+1] :
                                ind_s += 1
                                x.append(x_ax[ind_s])
                            x = rad2deg(np.array(x)) if rotation else np.array(x)
                            if graph_infos[graph]["multi_line"]:
                                for j in range(len(self.ko)):
                                    y = [graph_infos[graph]["function"][j](curve[ind_s_prec + i]) for i in range(len(x))]
                                    lines[i][graph][j].set_ydata(y)
                                    if max(y) > extremums[k][0]:
                                        extremums[k][0] = max(y)
                                    if min(y) < extremums[k][1]:
                                        extremums[k][1] = min(y)
                            else :
                                y = [graph_infos[graph]["function"](curve[ind_s_prec + j]) for j in range(len(x))]
                                lines[i][graph].set_ydata(y)
                                if max(y) > extremums[k][0]:
                                    extremums[k][0] = max(y)
                                if min(y) < extremums[k][1]:
                                    extremums[k][1] = min(y)


                            if i == len(limit_pts) - 2:
                                if y_lims[graph] is not None:
                                    axes[graph].set_ylim(y_lims[graph][0], y_lims[graph][1])
                                else :
                                    diff = (extremums[k][0] - extremums[k][1]) * margin_pc
                                    axes[graph].set_ylim(extremums[k][1] - diff, extremums[k][0] + diff)


                    else :
                        if graph_infos[graph]["multi_line"]:
                            max_y = -np.inf
                            min_y = np.inf
                            for j in range(len(self.ko)):
                                y = [graph_infos[graph]["function"][j](curve[i]) for i in range(len(x_ax))]
                                lines[0][graph][j].set_ydata(y)
                                y = [y_i for y_i in y if not np.isnan(y_i) and not np.isinf(y_i)]
                                mx_y = max(y)
                                mn_y = min(y)
                                if mx_y > max_y:
                                    max_y = mx_y
                                if mn_y < min_y:
                                    min_y = mn_y
                            diff = (max_y - min_y) * margin_pc
                        else :
                            y = [graph_infos[graph]["function"](curve[i]) for i in range(len(x_ax))]
                            lines[0][graph].set_ydata(y)
                            max_y = max([y_i for y_i in y if not np.isnan(y_i) and not np.isinf(y_i)])
                            min_y = min([y_i for y_i in y if not np.isnan(y_i) and not np.isinf(y_i)])
                            diff = (max_y - min_y) * margin_pc

                        if y_lims[graph] is not None:
                            axes[graph].set_ylim(y_lims[graph][0], y_lims[graph][1])
                        else :
                            axes[graph].set_ylim(min_y - diff, max_y + diff)

            buttons.on_clicked(update_bifurcation)
            if not save:
                update_bifurcation(f"Bif {bifurcation_index + 1}")

        # if abs(x_ax[0] - x_ax[-1]) > deg2rad(0.1) and rotation or abs(x_ax[0] - x_ax[-1]) > 0.5 and not rotation:
        #     frames = [ i if i < len(curve) else len(curve) - (i % len(curve) + 1) for i in range(len(curve) * 2)]
        # else:
        step = max(1, len(curve) // 200)  # Adjust the step to have at most 200 frames
        frames = range(0, len(curve), step)
        # Create animation
        if dynamic == "animation":
            anim = FuncAnimation(fig, animate, frames=frames, interval=50, blit=False, repeat=True)
        

        
        plt.subplots_adjust(hspace=0.3, wspace=0.3)

        if save:
            name = save_options["name"] if "name" in save_options else ""
            path = save_options["path"] if "path" in save_options else ""
            time = save_options["time"] if "time" in save_options else 10
            if name == "":
                name = self.name
            if path == "":
                path = OUTPUT_PATH + "/animations/"
            elif path[-1] != "\\" and path[-1] != "/":
                path += "/"

            if dynamic == "animation":
                anim.save(path + f"animation_{name}.gif", writer='pillow', fps=len(frames)/time, dpi=dpi) # type: ignore
                print(f"Saved animation to {path + f'animation_{name}.gif'}")
            else :
                animate(0)
                plt.savefig(path + f"img_{name}.svg") # type: ignore
                print(f"Saved graph to {path + f'img_{name}.svg'}")
            plt.close()
            plt.clf()
        else:
            plt.show()

