import os
import json

def _get_config():
    config_path = get_config_default()
    if not os.path.exists(config_path) :
        os.makedirs(config_path)
        reset_config()
    with open(config_path, "r") as f:
        return json.load(f)

def _set_config(config : dict):
    with open(get_config_default(), "w") as f:
        json.dump(config, f, indent=4)

def reset_config():
    """
        reset config file
    """
    config = {
        "material_path": "",
        "output_path": "",
    }
    _set_config(config)

def get_config_default():
    return os.path.join(os.path.dirname(__file__), "config.json")

## ---------------- Material path ---------------- ##

def get_material_path():
    """
        Get path to folder with material profiles parameters
    """
    config = _get_config()
    material_path = config["material_path"]
    if material_path == "":
        material_path = os.path.join(os.path.dirname(__file__), "LaserParams", "material_profiles")
        config["material_path"] = material_path
        _set_config(config)
    if not os.path.exists(material_path):
        raise FileNotFoundError(f"{material_path} does not exist")
    return material_path

def set_material_path(path):
    """
        Set path to folder with material profiles parameters
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist")
    config = _get_config()
    if path[-1] != "/":
        path += "/"
    config["material_path"] = path
    print(f"The path for materials file is now {path}")
    _set_config(config)

def get_materials_default():
    return os.path.join(os.path.dirname(__file__), "LaserParams","material_profiles","default.csv")




## ---------------- Output path ---------------- ##

def get_output_path():
    """
        get output path
    """
    config = _get_config()
    output_path = config["output_path"]
    if output_path == "":
        output_path =  os.path.expanduser("~") + "\\ot_output\\"
        os.makedirs(output_path, exist_ok=True)
        config["output_path"] = output_path
        _set_config(config)
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"Path to {output_path} does not exist")
    return output_path

def set_output_path(path, create_if_not_exists : bool = False):
    """
        change output path
    """
    if not os.path.exists(path):
        if create_if_not_exists:
            os.makedirs(path, exist_ok=True)
        else:
            raise FileNotFoundError(f"Path to {path} does not exist")
    config = _get_config()
    if path[-1] != "/":
        path += "/"
    config["output_path"] = path
    print(f"The path for output file is now {path}")
    _set_config(config)


# from .decoupe_laser import *
from . import Geometry, LaserParams, Pattern
__all__ = [
    "Geometry", 
    "LaserParams",
    "Pattern", 
]
