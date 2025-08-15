# CWDF
A Change-adaptive Spatiotemporal Data Fusion Method for Dynamic Water Scenarios Using Satellite Imagery.  

Python code for CWDF
Available time: 13/8/2025

## Requirement for Python:
* Python 
* gdal
* torch
* numpy
* scipy 
* idlwrap
* guided-filter-pytorch


## Requirement for input images:
* Format: recognized by GDAL, GeoTif is recomended
* Size: fine image and coarse images should be in the same size (e.g., 800*800)
* Band number: only 6 bands is tested

## Input:
1. Fine image at T1
2. Coarse image at T1
3. Coarse image at T2

## Output:
* Fine Prediction  image at T2
