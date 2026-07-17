#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 10:16:05 EDT 2025

@author: Andrius Burnelis
"""
from setuptools import setup
from Cython.Build import cythonize
import numpy

def main():
    setup(
        name = 'F_BaseModel',
        ext_modules = cythonize("./c_base_model_f_wave_unc.pyx"),
        include_dirs = [numpy.get_include()],
        zip_safe = False,
    )

if __name__ == "__main__":
    main()