"""The version, in a module of its own.

With an editable install, a folder named ``amnis`` in the working directory (the
default data directory is ``~/amnis/data``) hides ``amnis/__init__.py`` but not its
modules. Nothing in the package may therefore import a name from ``__init__``.
"""

__version__ = "0.3.0"
