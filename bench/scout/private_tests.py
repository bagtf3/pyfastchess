"""Run tests/ against the extension in build/pyd, never the installed one.
Usage: private_tests.py [test file ...]"""
import os
import shutil
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(ROOT, "build", "pkg", "pyfastchess")
ORT = os.path.join(ROOT, "..", "pyfastchess", "third_party", "onnxruntime", "lib")
if not os.path.isdir(PKG):
    shutil.copytree(os.path.join(ROOT, "src", "pyfastchess"), PKG)
    shutil.copy(os.path.join(ORT, "onnxruntime.dll"), PKG)
    shutil.copy(os.path.join(ROOT, "build", "pyd", "Release", "_core.cp310-win_amd64.pyd"), PKG)
# the editable install's finder outranks sys.path
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildInplaceFinder"]
sys.path.insert(0, os.path.dirname(PKG))
os.chdir(ROOT)

import pytest
import pyfastchess._core as core

assert os.path.abspath(core.__file__).startswith(PKG), core.__file__
print("testing", core.__file__)
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", *(sys.argv[1:] or ["tests"])]))
