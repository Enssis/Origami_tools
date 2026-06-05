# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from pathlib import Path
from datetime import datetime

# Read version from pyproject.toml
def get_version():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    pyproject_path = Path(__file__).parent.parent.parent.parent / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)
    return data["project"]["version"]

# Set Sphinx version and release
version = get_version()
release = version
sys.path.insert(0, os.path.abspath('../../../src'))  # Path to src/ directory  

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'origami_tools'
author = 'Druart Mateo'
year = datetime.now().year
copyright = f'2025-{year}, Druart Mateo'
# release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
    'sphinx.ext.coverage',
    'sphinx.ext.doctest',
    'sphinx.ext.autosummary',
    'sphinx.ext.graphviz',
    'sphinx.ext.ifconfig',
    'matplotlib.sphinxext.plot_directive',
    'IPython.sphinxext.ipython_console_highlighting',
    'IPython.sphinxext.ipython_directive',
    'sphinx.ext.mathjax',
    'sphinx_copybutton',
    'sphinx_design',
    'sphinx.ext.imgconverter',
]

templates_path = ['_templates']
exclude_patterns = []

napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True

intersphinx_mapping = {
    'numpy': ('https://numpy.org/doc/stable/', None)
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output


html_static_path = ['_static']
html_css_files = ['custom.css']
html_title = 'origami_tools Documentation'  # Title in browser tabs 
html_logo = '_static/logo_gabi_500.svg'

# conf.py
# Theme
html_theme = 'pydata_sphinx_theme'
html_theme_options = {
    # Customize the theme
    "github_url": "https://github.com/Enssis/Origami_tools",
    "twitter_url": "",  # Optional: Add Twitter URL
    "logo": {
        "image_light": "_static/logo_gabi_500.svg",  # Logo for light mode
        "image_dark": "_static/logo_gabi_500.svg",   # Logo for dark mode
        "text": "Origami Tools",                  # Text to display if logo is missing
    },
    "favicon": "_static/logo_gabi_500.svg",        # Favicon
    "navigation_with_keys": False,              # Enable keyboard navigation
    "collapse_navigation": False,               # Collapse sidebar by default
    "sticky_navigation": True,                   # Sticky sidebar
    "navigation_depth": 4,                      # Depth of the sidebar TOC
    "show_toc_level": 2,                         # Depth of the TOC in the sidebar
    "header_links_before_dropdown": 4,          # Number of links to show before dropdown
    "use_edit_page_button": True,               # Show "Edit on GitHub" button
    "edit_page_url_template": "https://github.com/Enssis/Origami_tools/edit/main/docs/source/{filename}",
}

html_context = {
    'display_github': True,
    'github_user': 'Enssis',
    'github_repo': 'Origami_tools',
    'github_version': 'main',
    'theme_navbar_links': [
        ('User Guide', 'user/index'),
        ('Quick Start', 'user/quickstart'),
        ('API Reference', 'api/index'),
    ],
}

autosummary_generate = True


# Enable copybutton for all code blocks
copybutton_prompt_text = r">>> |\.\.\. |-> "  # Regex to match >>>, ..., and -> prompts
copybutton_prompt_is_regexp = True
copybutton_copy_empty_lines = False
copybutton_line_continuation_character = "\\"

# # conf.py
# html_sidebars = {
#     '**': [  # All pages
#         'about.html',
#         'navigation.html',
#         'relations.html',
#         'searchbox.html',
#     ],
#     'user/index': [  # Custom sidebar for user_guide.rst
#         'about.html',
#         'navigation.html',
#         'relations.html',
#         'searchbox.html',
#         'custom_template.html',  # Optional: Add a custom template
#     ],
# }