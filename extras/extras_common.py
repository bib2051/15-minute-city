"""
extras_common.py - lets the scripts of this folder import the modules of analysis/ and pipeline/, and names their
output folder, Results/extras.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _folder in ('pipeline', 'analysis'):
    sys.path.insert(0, os.path.join(HERE, os.pardir, _folder))
EXTRAS = os.path.join('Results', 'extras')


def extras_path(name, sub=None):
    """Path of an output file in Results/extras (or in a subfolder of it)."""
    folder = os.path.join(EXTRAS, sub) if sub else EXTRAS
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)
