# -*- coding: utf-8 -*-
"""
CWDF.py: A Python implementation of the Classification and Weighting-based
Data Fusion (CWDF) algorithm for spatio-temporal satellite image fusion.
"""

import numpy as np
from osgeo import gdal
from scipy.interpolate import Rbf
from isodata import myISODATA
import time
import collections
from scipy.ndimage import distance_transform_edt
import idlwrap
from guided_filter_pytorch.guided_filter import FastGuidedFilter, GuidedFilter
import torch
import os

# Allows the script to run even if there are duplicate OpenMP libraries.
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def read_raster(infile):
    """
    Reads a raster file using GDAL and returns its dimensions and data.
    """
    gdal.PushErrorHandler('CPLQuietErrorHandler')
    gdal.UseExceptions()
    try:
        fp = gdal.Open(infile)
        if fp is None:
            raise IOError(f"Error: Could not open the file {infile}")
    except RuntimeError as e:
        print(f"GDAL Error opening {infile}: {e}")
        return None, None, None

    cols = fp.RasterXSize
    rows = fp.RasterYSize
    nb = fp.RasterCount
    if nb == 1:
        band = fp.GetRasterBand(1)
        data = band.ReadAsArray()
        data = data.reshape(1, rows, cols)
    else:
        data = np.zeros([nb, rows, cols])
        for i in range(nb):
            band = fp.GetRasterBand(i + 1)
            data[i, :, :] = band.ReadAsArray()
    return rows, cols, data


def write_image(band_data, output_path, reference_ds_path):
    """
    Writes a multi-band numpy array to a raster file using a reference for projection.
    """
    in_ds = gdal.Open(reference_ds_path)
    if band_data is None or len(band_data) == 0:
        return

    img_height, img_width = band_data[0].shape
    num_bands = len(band_data)

    if 'int8' in band_data[0].dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in band_data[0].dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(output_path, img_width, img_height, num_bands, datatype)

    if dataset is not None:
        for i in range(num_bands):
            dataset.GetRasterBand(i + 1).WriteArray(band_data[i])

    dataset.SetGeoTransform(in_ds.GetGeoTransform())
    dataset.SetProjection(in_ds.GetProjection())
    dataset = None
    in_ds = None

def get_class_pixel_counts(class_counter, class_labels):
    """Extracts pixel counts for each class label from a collections.Counter object."""
    pixel_counts = []
    for label in class_labels:
        pixel_counts.append(class_counter[label])
    return pixel_counts


def downsample_small_size(array, factor):
    """Downsamples a 3D array by averaging over blocks using loops."""
    x_size = int(array.shape[2] / factor)
    y_size = int(array.shape[1] / factor)
    band_num = array.shape[0]
    out = np.zeros(shape=(band_num, y_size, x_size)).astype(array.dtype)

    for x in range(x_size):
        for y in range(y_size):
            for b in range(band_num):
                out[b, y, x] = np.average(array[b, y * factor:(y + 1) * factor, x * factor:(x + 1) * factor])
    return out


def tps_interpolation(row_c, col_c, image_c, row_ind, col_ind, nb, ns, chunk_size=9600):
    """
    Performs Thin Plate Spline (TPS) interpolation using Radial Basis Functions (Rbf) in chunks.

    Args:
        row_c, col_c: Row and column coordinates of the coarse-resolution image.
        image_c: The coarse-resolution change array, shape (nb, nl_c, ns_c).
        row_ind, col_ind: Row and column coordinates of the target fine-resolution image.
        nb: Number of bands.
        ns: Number of columns in the fine-resolution image.
        chunk_size: Processing chunk size to manage memory usage.

    Returns:
        np.ndarray: The interpolated fine-resolution array, shape (nb, nl, ns).
    """
    nl = row_ind.shape[0]
    n_chunks = (len(row_ind.ravel()) + chunk_size - 1) // chunk_size
    result_tps = np.zeros((nb, nl, ns))

    for ib in range(nb):
        rbf = Rbf(row_c.ravel(), col_c.ravel(), (image_c[ib, :, :]).ravel(), function='multiquadric')

        for i in range(n_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, len(row_ind.ravel()))

            chunk_length = end - start
            tps_chunk = rbf(row_ind.ravel()[start:end], col_ind.ravel()[start:end])

            num_rows = chunk_length // ns
            # Ensure there are full rows to reshape
            if num_rows > 0:
                tps_chunk_reshaped = tps_chunk.reshape((num_rows, ns))
                start_row = start // ns
                end_row = start_row + num_rows
                result_tps[ib, start_row:end_row, :] = tps_chunk_reshaped

    return result_tps


def calculate_distances(fine1_water):
    """Calculates Euclidean distance transforms for water and water edge masks."""
    # Ensure fine1_water is a boolean array for logical operations
    fine1_water_bool = fine1_water.astype(bool)

    # Find the water edge by XORing with a shifted version of itself
    water_edge = np.logical_xor(fine1_water_bool, np.roll(fine1_water_bool, 1, axis=0)) | \
                 np.logical_xor(fine1_water_bool, np.roll(fine1_water_bool, 1, axis=1))

    # Calculate distance to the nearest water edge
    d_edge = distance_transform_edt(~water_edge)
    # Calculate distance to the nearest water body
    d_water = distance_transform_edt(~fine1_water_bool)

    return d_edge, d_water

def rmse(array_a, array_b):
    """Calculates the Root Mean Square Error for each band."""
    array_a = array_a.astype("float")
    array_b = array_b.astype("float")
    num_bands = array_a.shape[0]
    rmse_results = []
    for band in range(num_bands):
        # The calculation is equivalent to np.sqrt(np.mean((a[band] - b[band])**2))
        rmse_results.append(np.sqrt(np.sum(((array_a[band, :, :] - array_b[band, :, :])) ** 2) / np.prod(array_a[band, :, :].shape)))
    return rmse_results

# transform the array into tensor
def make_tensor(in_array):
    """Transforms a NumPy array (H, W, C) into a PyTorch tensor (1, C, H, W)."""
    out_array = np.zeros(shape=[1, in_array.shape[-1], in_array.shape[0], in_array.shape[1]]).astype("float32")
    for band in range(in_array.shape[-1]):
        out_array[0][band] = in_array[:, :, band]
    return torch.from_numpy(out_array)


# transform the tensor into array
def make_array(tensor):
    """Transforms a PyTorch tensor (1, C, H, W) back into a NumPy array (H, W, C)."""
    tensor = tensor.detach().numpy()
    out_array = np.zeros(shape=[tensor.shape[2], tensor.shape[3], tensor.shape[1]]).astype(tensor.dtype)
    for band in range(tensor.shape[1]):
        out_array[:, :, band] = tensor[0][band]
    return out_array


# --- Configuration ---
# Create results directory if it doesn't exist
output_dir = 'results'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# File Paths (relative)
data_dir = 'data'
# Test demo (Area 2)
path1 = os.path.join(data_dir, '20041126_L_area2.tif')      # Fine T1
path2 = os.path.join(data_dir, '20041126_M_area2.tif')      # Coarse T1
path3 = os.path.join(data_dir, '20041212_M_area2.tif')      # Coarse T2
path4 = os.path.join(data_dir, 'water_area2_1126.tif')         # Water mask
path5 = os.path.join(data_dir, 'dem_area2.tif')            # DEM

# Output Paths
classification_labels_path = os.path.join(output_dir, 'classification_labels.tif')
stage2_output_path = os.path.join(output_dir, 'prediction_stage2_residual_alloc.tif')
stage3_output_path = os.path.join(output_dir, 'prediction_stage3_neighborhood_sim.tif')
final_output_path = os.path.join(output_dir, 'prediction_final_guided_filter.tif')


# --- Algorithm Parameters ---
# ISODATA Parameters
min_class = 2
max_class = 8  # This variable is defined but not used in the ISODATA call
I = 100
maxStdv = 500
minDis = 500
minS = 200
M = 0.05
DN_min = 0.0
DN_max = 10000.0
# Spatial scale factor
scale_factor = 16

print("--- Starting CWDF Algorithm ---")

# --- Load Data ---
print("Step 0: Loading data...")
nl, ns, fine1 = read_raster(path1)
_, _, coarse1 = read_raster(path2)
_, _, coarse2 = read_raster(path3)
_, _, fine1_water = read_raster(path4)
_, _, DEM = read_raster(path5)

# Check if data loaded correctly
if fine1 is None:
    print("Error: Failed to load input data. Exiting.")
    exit()

fp = gdal.Open(path1)
nb = fp.RasterCount
print(f"Data loaded. Image dimensions: {nl}x{ns} with {nb} bands.")


# --- Stage 1: Classification (ISODATA on stacked [change_TPS, fine1]) ---
print("\n--- Stage 1: Image Classification ---")
# Separate classification for land and water, then combine
land_mask = (fine1_water == 0)
water_mask = (fine1_water == 1)

land_mask = land_mask.transpose(1, 2, 0)  # Move band axis to the end for masking
water_mask = water_mask.transpose(1, 2, 0)

# Define coarse resolution dimensions
ns_c = int(np.floor(ns / scale_factor))
nl_c = int(np.floor(nl / scale_factor))

# Get fine-resolution change image via TPS interpolation
row_c = np.zeros((nl_c, ns_c)).astype(float)
col_c = np.zeros((nl_c, ns_c)).astype(float)
T1 = time.time()
ii = 0
index_f = np.zeros((nl, ns)).astype(int)
index_c = np.zeros((nl_c, ns_c)).astype(int)
for i in range(0, ns_c):
    for j in range(0, nl_c):
        index_f[j * scale_factor:(j + 1) * scale_factor, i * scale_factor:(i + 1) * scale_factor] = ii
        index_c[j, i] = ii
        ii = ii + 1.0

# Create fine-resolution coordinate grids
row_ind = np.zeros((nl, ns)).astype(int)
col_ind = np.zeros((nl, ns)).astype(int)
for i in range(0, ns):
    col_ind[:, i] = i
for i in range(0, nl):
    row_ind[i, :] = i

print("Step 1.1: Resampling images to coarse resolution for TPS.")
# Resample images to coarse resolution by averaging
fine_c1 = np.zeros((nb, nl_c, ns_c)).astype(float)
coarse_c1 = np.zeros((nb, nl_c, ns_c)).astype(float)
coarse_c2 = np.zeros((nb, nl_c, ns_c)).astype(float)
for ic in range(0, ns_c):
    for jc in range(0, nl_c):
        ind_c = np.where(index_f == index_c[jc, ic])
        row_c[jc, ic] = np.mean(row_ind[ind_c])
        col_c[jc, ic] = np.mean(col_ind[ind_c])
        for ib in range(0, nb):
            fine_c1[ib, jc, ic] = np.mean((fine1[ib, :, :])[ind_c])
            coarse_c1[ib, jc, ic] = np.mean((coarse1[ib, :, :])[ind_c])
            coarse_c2[ib, jc, ic] = np.mean((coarse2[ib, :, :])[ind_c])

print("Step 1.2: Performing Thin Plate Spline (TPS) interpolation...")
coarse_change_c = coarse_c1 - coarse_c2
change_tps = np.zeros((nb, nl, ns)).astype(float)

# TPS Interpolation
chunk_size = 6400  # Adjust based on system memory
n_chunks = (len(row_ind.ravel()) + chunk_size - 1) // chunk_size
for ib in range(nb):
    rbf = Rbf(row_c.ravel(), col_c.ravel(), (coarse_change_c[ib, :, :]).ravel(), function='multiquadric')
    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, len(row_ind.ravel()))
        chunk_length = end - start
        tps_chunk = rbf(row_ind.ravel()[start:end], col_ind.ravel()[start:end])
        num_rows = chunk_length // ns
        tps_chunk_reshaped = tps_chunk.reshape((num_rows, ns))
        start_row = start // ns
        end_row = start_row + num_rows
        change_tps[ib, start_row:end_row, :] = tps_chunk_reshaped

T2 = time.time()
print(f"TPS interpolation completed in {T2 - T1:.2f} seconds.")

# Prepare input for ISODATA: stack of TPS-estimated change and fine T1 image
u = np.zeros([nb * 2, nl, ns])
u[:nb, :, :] = change_tps
u[nb:, :, :] = fine1.copy()

# write_image(u, u_path, path1)
# print(f'Classification input image saved to: {u_path}')

# ISODATA parameters
params = {"K": min_class, "I": I, "P": 2, "maxStdv": maxStdv, "minDis": minDis, "minS": minS, "M": M}

image_new = u.transpose(1, 2, 0)  # move band axis to the end

image_land = image_new * land_mask
image_water = image_new * water_mask

invalid_value = -999
# Expand masks for broadcasting and replace non-relevant areas with an invalid value
land_mask_expanded = np.broadcast_to(land_mask, image_new.shape)
image_land = np.where(land_mask_expanded, image_land, invalid_value)
water_mask_expanded = np.broadcast_to(water_mask, image_new.shape)
image_water = np.where(water_mask_expanded, image_water, invalid_value)

print("Step 1.3: Running ISODATA classification for land and water areas...")
labels_water, centers_water = myISODATA(image_water, parameters=params)
labels_land, centers_land = myISODATA(image_land, parameters=params)

# Combine classification results, ensuring unique labels
# labels_land += 1
labels_water += (np.max(labels_land) + 1)

land_mask_2d = np.squeeze(land_mask)
water_mask_2d = np.squeeze(water_mask)

combined_labels = np.zeros_like(labels_land)
combined_labels[land_mask_2d] = labels_land[land_mask_2d]
combined_labels[water_mask_2d] = labels_water[water_mask_2d]

print("Classification finished. Combining land and water classes.")
final_labels = combined_labels
labels0_reshape = final_labels.reshape(1, nl, ns)
write_image(labels0_reshape, classification_labels_path, path1)
print(f'Classification label image saved to: {classification_labels_path}')

# --- Stage 2: M1 (Residual allocation with TPS & DEM/Water-aware weights) ---
print("\n--- Stage 2: Residual Allocation ---")
print("Step 2.1: Initializing data for residual analysis.")
_, _, classes_img = read_raster(classification_labels_path)

water_mask = (fine1_water == 1)  # Reloading mask just in case, shape (1, H, W)
label_list = np.unique(classes_img.flatten())

# --- Error rejection ---
delta_M_img = coarse2 - coarse1
delta_M_img_small = downsample_small_size(delta_M_img, scale_factor)

d_edge, d_water = calculate_distances(fine1_water.squeeze())

# Calculate RRI to decide on error handling
rmse_L1_M1 = np.average(rmse(downsample_small_size(fine1, scale_factor), downsample_small_size(coarse1, scale_factor)))
rmse_M2_M1 = np.average(
    rmse(downsample_small_size(coarse1, scale_factor), downsample_small_size(coarse2, scale_factor)))
RRI = rmse_M2_M1 / rmse_L1_M1

# Pixels with significant error will be excluded from unmixing
if RRI < 10:
    # difference between M1 and M2
    dif_M2_M1 = np.sqrt(np.sum(delta_M_img_small ** 2, axis=0) / nb) / rmse_M2_M1
    # difference between M1 and L1
    dif_M1_L1 = np.sqrt(
        np.sum((downsample_small_size(fine1, scale_factor) - downsample_small_size(coarse1, scale_factor)) ** 2,
               axis=0) / nb) / rmse_L1_M1
    # error metric
    error_metrics = dif_M1_L1 / dif_M2_M1
    error_metrics = error_metrics / np.max(error_metrics)
    # threshold at 95%
    error_metrics_sorted = error_metrics.ravel().copy()
    error_metrics_sorted.sort()
    threshold = error_metrics_sorted[int(error_metrics_sorted.shape[0] * 0.95)]
    # find pixels with large error
    M_error_position = np.where(error_metrics >= threshold, 1, 0)
else:
    # If RRI is large, assume input images are well-aligned
    M_error_position = np.zeros(shape=(nl_c, ns_c))

# --- Spectral Unmixing ---
print("Step 2.2: Performing spectral unmixing to predict initial change.")
pre_delta_img = np.zeros(shape=fine1.shape)
para_list = []
y_list = []
# Process one coarse block at a time
for i in range(ns_c):
    for j in range(nl_c):
        block_classes = classes_img[j * scale_factor:(j + 1) * scale_factor,
                        i * scale_factor:(i + 1) * scale_factor].flatten()
        para = get_class_pixel_counts(collections.Counter(block_classes), label_list)
        if M_error_position[j, i] == 0:
            para_list.append(para)
            y_list.append(delta_M_img_small[:, j, i])

para_mat = np.mat(para_list)
y_mat = np.mat(y_list)

for b in range(nb):
    # Solve linear system for per-class change: para_mat * b_para = y_mat_band
    # The scaling factor term is squared because it's an area
    y_mat_band = y_mat[:, b] * (scale_factor * scale_factor)
    b_para = np.linalg.lstsq(para_mat, y_mat_band, rcond=None)[0]

    # Assign change to pixels based on their class
    for i in range(label_list.shape[0]):
        mask = (classes_img == label_list[i]).squeeze()
        pre_delta_img[b, :, :] += mask * b_para[i].item()

L2_1 = pre_delta_img + fine1

# --- Residual Distribution ---
print("Step 2.3: Calculating and distributing residuals.")
fine_c1 = downsample_small_size(fine1, scale_factor)
coarse_c1 = downsample_small_size(coarse1, scale_factor)
coarse_c2 = downsample_small_size(coarse2, scale_factor)
L2_1_c = downsample_small_size(L2_1, scale_factor)

predict_change_c = L2_1_c - fine_c1
real_change_c = coarse_c2 - coarse_c1
change_R = real_change_c - predict_change_c

# Use TPS to predict L2 from coarse T2
L2_tps = tps_interpolation(row_c, col_c, coarse_c2, row_ind, col_ind, nb, ns)

# allowed minmum value for each band at t2
min_allow = np.zeros(nb).astype(float)
max_allow = np.zeros(nb).astype(float)
for ib in range(0, nb):
    min_allow0 = np.min([np.min(coarse2[ib, :, :]), np.min(L2_1[ib, :, :])])
    min_allow[ib] = np.max([min_allow0, DN_min])
    max_allow0 = np.max([np.max(coarse2[ib, :, :]), np.max(L2_1[ib, :, :])])
    max_allow[ib] = np.min([max_allow0, DN_max])

# --- Calculate Heterogeneity Index ---
print("Step 2.4: Calculating heterogeneity index...")
het_index = np.zeros((nl, ns)).astype(float)
w_het = 25  # Window radius for heterogeneity
classes_img = classes_img.reshape(nl, ns)
for i in range(0, ns):
    for j in range(0, nl):
        # define window location
        ai = int(np.max([0, i - w_het]))
        bi = int(np.min([ns - 1, i + w_het]))
        aj = int(np.max([0, j - w_het]))
        bj = int(np.min([nl - 1, j + w_het]))
        class_t = classes_img[j, i]
        # select same-class pixels
        window = classes_img[aj:bj + 1, ai:bi + 1]
        ind_same_class = np.where(window == class_t)
        num_sameclass = ind_same_class[0].size  # Safe way to count elements
        het_index[j, i] = float(num_sameclass) / window.size

DEM = DEM.reshape(nl, ns)

# --- Distribute Residuals with Weights ---
print("Step 2.5: Distributing residuals based on weighted model (TPS, DEM, Water Distances).")
change_21 = np.zeros((nb, nl, ns)).astype(float)
sigma = 100.0  # Parameter for DEM weighting
for ic in range(0, ns_c):
    for jc in range(0, nl_c):
        ind_c = np.where(index_f == index_c[jc, ic])
        num_ii = ind_c[0].size

        for ib in range(0, nb):
            diff_change = change_R[ib, jc, ic]
            w_change_tps = (L2_tps[ib, :, :])[ind_c] - (L2_1[ib, :, :])[ind_c]

            if diff_change <= 0:
                ind_noc = np.where(w_change_tps > 0)
                if ind_noc[0].size > 0:
                    w_change_tps[ind_noc] = 0
            else:
                ind_noc = np.where(w_change_tps < 0)
                if ind_noc[0].size > 0:
                    w_change_tps[ind_noc] = 0

            w_change_tps = np.abs(w_change_tps)
            w_unform = np.full(num_ii, np.abs(diff_change), dtype=float)

            # Calculate base weight
            w_base = w_change_tps * het_index[ind_c] + w_unform * (1.0 - het_index[ind_c]) + 0.000001

            # Get DEM values for the block
            dem_values = DEM[ind_c]
            water_mask_squeezed = water_mask.squeeze()

            # Ensure water mask is boolean and select valid indices
            valid_indices = np.where(water_mask_squeezed[ind_c])[0]
            water_dem_values = dem_values[valid_indices] if valid_indices.size > 0 else np.array([])

            # Calculate DEM weight
            if water_dem_values.size > 0:
                mean_dem = np.mean(water_dem_values)
                w_dem = np.exp(-np.abs(dem_values - mean_dem) / sigma)
                if np.mean(w_dem) != 0:
                    w_dem = w_dem / np.mean(w_dem)
            else:
                w_dem = np.ones_like(dem_values, dtype=float)

            # Distinguish water and non-water pixels
            is_water_pixel = (fine1_water.squeeze() == 1)
            n_water_pixel_ind = ~is_water_pixel[ind_c]
            is_water_pixel_ind = is_water_pixel[ind_c]

            # Calculate final weight
            w_final = np.zeros_like(dem_values, dtype=float)
            if is_water_pixel_ind.any():
                # For water pixels, use distance to edge
                w_edge = 1 / (d_edge[ind_c] + 1)
                w_edge = w_edge / np.mean(w_edge)
                w_final[is_water_pixel_ind] = w_base[is_water_pixel_ind] * w_edge[is_water_pixel_ind]

                # For land pixels, use distance to water and DEM
                if np.any(n_water_pixel_ind):
                    w_distance_land = 1 / (d_water[ind_c][n_water_pixel_ind] + 1)
                    if np.mean(w_distance_land) > 0:
                        w_distance_land = w_distance_land / np.mean(w_distance_land)
                    w_final[n_water_pixel_ind] = w_base[n_water_pixel_ind] * w_distance_land * w_dem[n_water_pixel_ind]
            else:
                # If no water pixels in block, all are land pixels
                w_distance = 1 / (d_water[ind_c] + 1)
                if np.mean(w_distance) > 0:
                    w_distance = w_distance / np.mean(w_distance)
                w_final[n_water_pixel_ind] = w_base[n_water_pixel_ind] * w_distance * w_dem[n_water_pixel_ind]

            # Avoid extreme weights
            ind_extrem = np.where(w_final > 10)
            if ind_extrem[0].size > 0:
                w_final[ind_extrem] = np.mean(w_final)

            if np.mean(w_final) > 0:
                w_final = w_final / np.mean(w_final)

            # Assign residual based on final weight
            temp = change_21[ib, :, :]
            temp[ind_c] = w_final * diff_change
            change_21[ib, :, :] = temp

#fine2_2 = fine1 + change_21
fine2_2 = L2_1 + change_21

for ib in range(0, nb):
    temp = fine2_2[ib, :, :]
    ind_min = np.where(temp < min_allow[ib])
    if ind_min[0].size > 0:
        temp[ind_min] = min_allow[ib]
    ind_max = np.where(temp > max_allow[ib])
    if ind_max[0].size > 0:
        temp[ind_max] = max_allow[ib]
    fine2_2[ib, :, :] = temp

write_image(fine2_2.reshape(nb, nl, ns), stage2_output_path, path1)
print(f"Stage 2 intermediate prediction saved to: {stage2_output_path}")

# --- Stage 3: M3 (Neighborhood similarity fusion) ---
print("\n--- Stage 3: Neighborhood Similarity Fusion ---")
print("Step 3.1: Searching for similar neighboring pixels to refine change prediction.")
_, _, classification_labels = read_raster(classification_labels_path)
num_classes = int(np.max(classification_labels))
_, _, stage2_prediction = read_raster(stage2_output_path)
change_21 = stage2_prediction - fine1

# Parameters for similarity search
num_similar_pixel = 20
w = 25  # search window radius
background = 0
background_band = 3  # Band index (1-based) for background check
DN_min = 0.0
DN_max = 100000.0

fine2_v2_full = np.zeros([nb, nl, ns]).astype(float)

# Pre-calculate Euclidean distance for a full window to optimize calculations inside the loop
# Note: D_temp1, d1, etc. are retained from the original code to ensure identical output.
D_temp1 = w - np.tile((idlwrap.indgen(w * 2 + 1)), (int(w * 2 + 1), 1))
d1 = np.power(D_temp1, 2)
D_temp2 = w - np.tile(idlwrap.indgen(1, w * 2 + 1), (1, int(w * 2 + 1)))
d2 = np.power(D_temp2, 2)
D_D_all = np.sqrt(d1 + d2).flatten()

# Per-band similarity threshold
similar_th = np.zeros(nb).astype(float)
for iband in range(0, nb):
    similar_th[iband] = np.std(fine1[iband, :, :]) * 2.0 / float(num_classes)

# Main loop: iterate through each target pixel
print("Processing all pixels in Stage 3. This may take a while...")
for j in range(nl):
    for i in range(ns):
        if fine1[background_band - 1, j, i] == background:  # Do not process background pixels
            fine2_v2_full[:, j, i] = fine1[:, j, i]
            continue

        # Define search window boundaries
        aj, bj = int(np.max([0, j - w])), int(np.min([nl - 1, j + w]))
        ai, bi = int(np.max([0, i - w])), int(np.min([ns - 1, i + w]))

        cj, ci = j - aj, i - ai  # location of target pixel within window

        # Search for similar pixels within the window
        similarity_scores = np.zeros((bj - aj + 1) * (bi - ai + 1)).astype(float)
        candidate_mask = np.ones((bj - aj + 1) * (bi - ai + 1)).astype(int)

        for ib in range(0, nb):
            band_candidate_mask = np.zeros((bj - aj + 1) * (bi - ai + 1)).astype(int)
            fine_window = fine1[ib, aj:bj + 1, ai:bi + 1]
            spectral_difference = np.abs(fine_window - fine_window[cj, ci])

            # Similarity is the sum of normalized differences across bands
            similarity_scores += (spectral_difference / (fine_window[cj, ci] + 0.00000001)).flatten()

            # A pixel is a candidate if its difference is below threshold for this band
            ind_cand = np.where(spectral_difference.flatten() < similar_th[ib])
            band_candidate_mask[ind_cand] = 1
            # Combine masks across bands (cumulative product acts as AND)
            candidate_mask = candidate_mask * band_candidate_mask

        candidate_indices = np.where(candidate_mask != 0)
        initial_candidate_count = candidate_indices[0].size

        if initial_candidate_count == 0:
            fine2_v2_full[:, j, i] = fine1[:, j, i] + coarse2[:, j, i] - coarse1[:, j, i]
            continue

        # Spatial distance calculation for the window
        if (bi - ai + 1) * (bj - aj + 1) < (w * 2.0 + 1) * (w * 2.0 + 1):  # Not a full window
            col_wind = np.tile(idlwrap.indgen(bi - ai + 1), (int(bj - aj + 1), 1))
            row_wind = np.tile(idlwrap.indgen(1, bj - aj + 1), (1, int(bi - ai + 1)))
            spatial_distances = np.sqrt((ci - col_wind) ** 2 + (cj - row_wind) ** 2).flatten() + 0.00001
        else:
            spatial_distances = D_D_all  # Full window

        # Combine spectral and spatial distance
        combined_metric = (similarity_scores[candidate_indices] + 0.00001) * (10.0 + spatial_distances[candidate_indices] / w)

        # Select the N most similar samples
        sorted_metric_indices = np.argsort(combined_metric, kind='mergesort')
        final_candidate_count = np.min([initial_candidate_count, num_similar_pixel])
        selected_candidate_indices = (candidate_indices[0])[sorted_metric_indices[0:int(final_candidate_count)]]

        # Normalize weights
        selected_spatial_distances = spatial_distances[selected_candidate_indices]
        inverse_weights = (1.0 + selected_spatial_distances / w) * (similarity_scores[selected_candidate_indices] + 1.0)
        inverse_weights = 1.0 / inverse_weights
        normalized_weights = inverse_weights / np.sum(inverse_weights)

        # Predict the change value for each band
        for iband in range(0, nb):
            change_window = change_21[iband, aj:bj + 1, ai:bi + 1]
            candidate_changes = (change_window.flatten())[selected_candidate_indices]
            predicted_change = np.sum(normalized_weights * candidate_changes)
            fine2_v2_full[iband, j, i] = fine1[iband, j, i] + predicted_change

print("Stage 3 processing complete.")

# Clamp values to the valid dynamic range
fine2_v2_full = np.clip(fine2_v2_full, DN_min, DN_max)

write_image(fine2_v2_full, stage3_output_path, path1)
print(f"Stage 3 prediction saved to: {stage3_output_path}")

# --- Stage 4: M2 (Guided filtering refinement) ---
print("\n--- Stage 4: Guided Filtering Refinement ---")
print("Step 4.1: Applying iterative guided filtering to refine the final prediction.")
max_value = 10000.0
_, _, stage3_prediction = read_raster(stage3_output_path)

# Normalize images for filtering
fine1_norm = fine1 / max_value
coarse1_norm = coarse1 / max_value
L2_1_norm = stage3_prediction / max_value

pre_delta_img = L2_1_norm - fine1_norm
pre_delta_img_last = pre_delta_img.transpose(1, 2, 0)  # to (H, W, C)
coarse1_last = coarse1_norm.transpose(1, 2, 0)
fine1_last = fine1_norm.transpose(1, 2, 0)

# Convert to PyTorch Tensors
M1_sr = make_tensor(coarse1_last)
L1_sr = make_tensor(fine1_last)
for i in range(2):  # Iterative refinement
    difference_sr = make_tensor(pre_delta_img_last)

    # Parameters for guided filter (radius, epsilon) can be changed.
    difference_FGF_sr = FastGuidedFilter(2, 0.1)(M1_sr, difference_sr, L1_sr)
    difference_GF_sr = GuidedFilter(2, 0.1)(L1_sr, difference_FGF_sr)

    difference_new = make_array(difference_GF_sr)
    pre_delta_img_last = difference_new  # Use refined delta for next iteration

pre_delta_img = pre_delta_img_last.transpose(2, 0, 1)

final_prediction = (fine1_norm + pre_delta_img) * max_value
final_prediction = np.clip(final_prediction, DN_min, DN_max)

write_image(final_prediction, final_output_path, path1)
print(f"Final prediction saved to: {final_output_path}")

print("\n--- Processing Complete ---")
print("Summary of output files:")
print(f"- Classification Labels: {classification_labels_path}")
print(f"- Stage 2 Prediction (Residual Allocation): {stage2_output_path}")
print(f"- Stage 3 Prediction (Neighborhood Similarity): {stage3_output_path}")
print(f"- Final Fused Image (Guided Filter): {final_output_path}")