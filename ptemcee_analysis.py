#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 20:46:15 EDT 2024

@author: Andrius Burnelis
"""
import numpy as np, sys; sys.path.append('./')
import corner
from autocorr_time import integrated_time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def process(model, directory, config, labels):
    # Set the file name
    file_name = directory + '/samples.npz'

    # # # Extract the run information from the yaml file
    # Data options
    E_min = float(config['data_options']['E_min'])
    E_max = float(config['data_options']['E_max'])
    which_data = str(config['data_options']['which_data'])

    # Load in the samples
    all_samples = np.load(file_name)['arr_0']

    samples_not_flat = all_samples[0] # Just the beta = 1 samples
    # Swap axes so it is in the shape (step, walker, parameter)
    samples_not_flat = np.swapaxes(samples_not_flat, 0, 1)

    # Look at the variances within each chain to determine if the walker is moving enough or if it is stuck.
    within_chain_means = np.mean(samples_not_flat[:, :, :], axis = 0)

    # Create an empty array of the within chain variances
    within_chain_var = np.empty(within_chain_means.shape)

    # Run a for loop across all walkers to compute the within chain variance
    for i in range(0, within_chain_means.shape[0]):
        within_chain_var[i, :] = np.sum(np.square(within_chain_means[i, :] - samples_not_flat[:, i, :]), axis = 0) / (samples_not_flat.shape[0] // 2)

    # Get the typical within chain variance W for each parameter
    W = np.median(within_chain_var, axis = 0)


    # Now we need to loop over each chain for each parameter to see how it compares to the typical variance
    bad_indices = []
    ratios = np.empty(within_chain_means.shape)
    # Loop over each parameter
    for i in range(0, within_chain_means.shape[1]):
        # Loop over the walkers
        for j in range(0, within_chain_means.shape[0]):
            ratio = np.sum(within_chain_var[j, i] / W[i]) / within_chain_means.shape[1]
            ratios[j, i] = ratio

    # Sum along each parameter, this value should be very close to 1.0. Select out the bad indices
    total_normalized_ratios = np.sum(ratios, axis = 1)
    bad_indices = np.where(total_normalized_ratios <= 0.9)[0]
    print('Found {} bad walkers at indices:'.format(bad_indices.shape[0]))
    print(bad_indices)

    if bad_indices.shape[0] != 0:
        # Remove the bad walkers
        samples_not_flat = np.delete(samples_not_flat, bad_indices, axis = 1)

    # Try to compute the autocorrelation time and thin
    try:
        ac_s = integrated_time(samples_not_flat)
        ac = int(np.ceil(np.max(ac_s)))
    except Exception as e:
        print('Autocorrelation time could not be computed: {}'.format(e))
        ac = 1

    samples_not_flat = samples_not_flat[::ac, :, :]
    print('Autocorrelation time: {}'.format(ac))

    # Flatten the samples
    len0, len1, len2 = samples_not_flat.shape
    samples = np.reshape(samples_not_flat, (len0 * len1, len2))
    print(samples.shape)

    # Generate the corner plot
    corner.corner(samples[:, :model.erp_dim + 2], labels = labels[:model.erp_dim + 2], quantiles = [0.16, 0.5, 0.84], title_fmt = '.4f', show_titles = True)
    plt.suptitle("E_min = {} MeV, E_max = {} MeV, {} data".format(E_min, E_max, which_data))
    plt.savefig(directory + '/corner_plot.png')

    # Generate the full corner plot
    corner.corner(samples[:], labels = labels, quantiles = [0.16, 0.5, 0.84], title_fmt = '.4f', show_titles = True)
    plt.suptitle("E_min = {} MeV, E_max = {} MeV, {} data".format(E_min, E_max, which_data))
    plt.savefig(directory + '/full_corner_plot.png')


def main():
    pass

if __name__ == "__main__":
    main()