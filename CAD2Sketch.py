"""Fusion 360 add-in loader entry point."""

import os
import sys
import tempfile
import traceback

import adsk.core


_loader_log = os.path.join(tempfile.gettempdir(), 'CAD2Sketch_loader.log')
_addin_directory = os.path.dirname(os.path.abspath(__file__))
if _addin_directory not in sys.path:
    sys.path.insert(0, _addin_directory)


def _log_loader(message):
    try:
        with open(_loader_log, 'a') as log_file:
            log_file.write(message + '\n')
    except Exception:
        pass


_log_loader('CAD2Sketch loader entered')
try:
    from cad2sketch.fusion.addin import run, stop
    _log_loader('CAD2Sketch module imports completed')
except Exception:
    _error = traceback.format_exc()
    _log_loader('CAD2Sketch module import failed:\n' + _error)
    try:
        adsk.core.Application.get().userInterface.messageBox(
            'CAD2Sketch failed while loading:\n' + _error)
    except Exception:
        pass
    raise
