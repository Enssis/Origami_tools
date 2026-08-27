import json
import os

default_config = {
    "origami_path": ""
}


def _get_config(): # Get the config file of the origami_saves
    origami_config_path = os.path.dirname(__file__) + "/origami_saves/config.json"
    if not os.path.exists(origami_config_path): # If the config file does not exist, create it with default values
        _set_config(default_config)
    with open(os.path.dirname(__file__) + "/origami_saves/config.json", "r") as f:
        return json.load(f)

def _set_config(config : dict): # Set the config file of the origami_saves
    with open(os.path.dirname(__file__) + "/origami_saves/config.json", "w") as f:
        json.dump(config, f, indent=4)


get_origami_saves_dir_default = lambda : os.path.dirname(__file__) + "/origami_saves/"

def set_origami_saves_dir_default(): # Set the default path of the origami_saves
    config = _get_config()
    config["origami_path"] = get_origami_saves_dir_default()
    _set_config(config)

def get_origami_saves_dir():
    """
        Get the path of the directory to save datas about created origamis
        If the path is not set or doesn't exist, it will be set to the default path (path/to/the/librairy/src/origami_tools/Origamis/origami_saves/)

        Returns
        -------
        str
            Path of the origami directory
        
        Raises
        ------
        FileNotFoundError
            If the path in the config file does not exist.
    """
    config = _get_config()
    origami_path = config["origami_path"]

    # If the path is not set, set it to the default path
    if origami_path == "": 
        origami_path = get_origami_saves_dir_default()
        config["origami_path"] = origami_path
        _set_config(config)

    # If the path does not exist, raise an error and set it to the default path
    if not os.path.exists(origami_path): 
        set_origami_saves_dir_default()
        raise FileNotFoundError(f"Path {origami_path} does not exist. The path has been reset to the default path {get_origami_saves_dir_default()}.")
    
    return origami_path

def set_origami_saves_dir(path):
    """
        Change the path of origami directory

        Raises
        ------
        FileNotFoundError
            If the path given does not exist.
    """

    # verify if the path exists, if not raise an error
    if not os.path.exists(path):
        raise FileNotFoundError(f"Le path {path} n'existe pas")
    
    #change the path in the config file and make it a directory path if it is not already
    config = _get_config()
    if path[-1] != "/":
        path += "/"
    config["origami_path"] = path
    
    print(f"The path for origami file is now {path}")
    _set_config(config)

from .kresling import *
from .assembly import *

__all__ = [
    "KTower",
    "KTAssembly",
]