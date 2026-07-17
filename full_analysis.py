#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 09:45:10 EDT 2025

@author: Andrius Burnelis
"""
import numpy as np, sys
import corner
from autocorr_time import integrated_time
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_loader import DataLoader
from set_model import initialize
from yaml import load, Loader


def generate_trace_plot(samples_not_flat, labels, save_path = None):
    """
    Generates a trace plot for the provided samples.
    """
    fig, axes = plt.subplots(samples_not_flat.shape[2], figsize = (20, 2 * samples_not_flat.shape[2]))
    for i in range(0, samples_not_flat.shape[2]):
        ax = axes[i]
        for j in range(0, samples_not_flat.shape[1]):
            ax.plot(samples_not_flat[:, :, i][:, j], '.', alpha = 0.3)
        ax.set_ylabel(labels[i] if labels is not None else f'Parameter {i + 1}')

    axes[-1].set_xlabel('Step Number')

    if save_path is not None:
        plt.savefig(save_path, bbox_inches = 'tight')
    plt.close(fig)


def median_cross_sections(samples, model, directory, config):
    """
    Plots the cross sections using the median values of the samples.
    """
    # Extract run information from the config
    E_min = float(config['data_options']['E_min'])
    E_max = float(config['data_options']['E_max'])
    which_data = str(config['data_options']['which_data'])
    sampling_method = str(config['sampling_options']['method'])
    
    # Load in the data
    loader = DataLoader(E_min, E_max, which_data)
    data = loader.get_data()

    # Separate out the samples into ERPs, truncation uncertainty, and normalizations
    if sampling_method == 'ptemcee':
        c_bar_squared = samples[0]
        Lambda_B = samples[1]
        map_params = samples[2:model.erp_dim + 2]
        map_normalizations = samples[model.erp_dim + 2:]
        model.set_cov_matrix(c_bar_squared, Lambda_B, map_params)
    elif sampling_method == 'emcee':
        map_params = samples[:model.erp_dim]
        map_normalizations = samples[model.erp_dim:]
    else:
        raise ValueError(f"Unsupported sampling method: {sampling_method}")
    
    # Compute the cross sections and get the errors
    cs = model.cs_theory(map_params, 2)
    cs_err = np.sqrt(np.diag(model.cov_matrix))

    som_Es = [0.706, 0.868, 1.292, 1.759, 2.137, 2.624, 2.624, 3.598, 4.342, 5.484]
    n_norms = map_normalizations.shape[0]

    fig, ax = plt.subplots(n_norms, figsize = (10, 7 * n_norms))

    if n_norms != 1:
        for i in range(0, data.shape[0]):
            ax[data[i, 4].astype(int)].errorbar(data[i, 1], data[i, 2], yerr = data[i, 3], fmt = 'o', color = 'black')
            ax[data[i, 4].astype(int)].errorbar(data[i, 1] + 1, cs[i] * map_normalizations[data[i, 4].astype(int)], yerr = cs_err[i] / np.abs(model.f_r[i])**2, fmt = 'o', color = 'orange', alpha = 0.7)

        for i in range(0, n_norms):
            ax[i].set_xlabel('$\\theta$ (degrees)')
            ax[i].set_ylabel('$\\frac{d\\sigma}{d\\Omega}$ / Ruth.')
            ax[i].set_title("{:.3f} MeV".format(som_Es[i]))
            ax[i].legend(['Data', 'Theory'], loc = 'upper right')
    else:
        ax.errorbar(data[:, 1], data[:, 2], yerr = data[:, 3], fmt = 'o', color = 'black')
        ax.errorbar(data[:, 1] + 1, cs * map_normalizations[0], yerr = cs_err / np.abs(model.f_r)**2, fmt = 'o', color = 'orange', alpha = 0.7)
        ax.set_xlabel('$\\theta$ (degrees)')
        ax.set_ylabel('$\\frac{d\\sigma}{d\\Omega}$ / Ruth.')
        ax.set_title("{:.3f} MeV".format(som_Es[0]))
        ax.legend(['Data', 'Theory'], loc = 'upper right')
    
    
    # Compute the chi squared for the median samples
    y2s = model.cs_theory(map_params, order = 2)
    norm = map_normalizations[data[:, 4].astype(int)]
    chi2 = model.chi_squared(y2s, norm)[0]

    ax[0].set_title("Cross Sections with Median Samples (Chi^2 / dof = {:.3f})".format(chi2 / data.shape[0]))

    plt.savefig(f"{directory}/median_cross_sections.png", bbox_inches = 'tight')
    plt.close(fig)

    print(f"Saved cross sections to {directory}/median_cross_sections.png")



def representative_cross_sections(samples, model, directory, config, fraction_of_samples = 0.25):
    pass



def process(model, directory, config, labels):
    """
    Process the samples from the specified directory and generate the analysis plots.
    """
    # Extract run information from the config
    # Data options
    E_min = float(config['data_options']['E_min'])
    E_max = float(config['data_options']['E_max'])
    which_data = str(config['data_options']['which_data'])

    # Sampler options
    n_burn = int(config['sampling_options']['n_burn'])
    n_steps = int(config['sampling_options']['n_steps'])
    sampling_method = str(config['sampling_options']['method'])

    # Get the file name of the samples
    samples_file = f'{directory}/samples.npz'

    print(f"Loading samples from file: {samples_file}")

    # Load the samples
    if sampling_method == 'ptemcee':
        all_samples = np.load(samples_file)['arr_0']
        samples_not_flat = all_samples[0] # Just the beta = 1 samples

        # Swap axes so it is in the shape (step, walker, parameter)
        samples_not_flat = np.swapaxes(samples_not_flat, 0, 1)
    else:
        raise ValueError(f"Unsupported sampling method: {sampling_method}")
    
    # Look at the variances within each chain to determine if the walker is stuck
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
    
    # The ptemcee samples already have the burn-in removed
    if sampling_method == 'emcee':
        samples_not_flat = samples_not_flat[n_burn:, :, :]

    # Try to compute the autocorrelation time and thin
    try:
        if sampling_method == 'ptemcee':
            ac_s = integrated_time(samples_not_flat)
        elif sampling_method == 'emcee':
            print("Autocorrelation time computation for emcee is not implemented yet. Using 1.")
            ac_s = np.ones(samples_not_flat.shape[2])
        else:
            raise ValueError(f"Unsupported sampling method: {sampling_method}")
    except:
        print('Autocorrelation time could not be computed, using 1.')
        ac_s = np.ones(samples_not_flat.shape[2])
    ac = int(np.max(ac_s))

    samples_not_flat = samples_not_flat[::ac, :, :]
    print('Autocorrelation time: {}'.format(ac))

    # Flatten the samples
    len0, len1, len2 = samples_not_flat.shape
    samples = np.reshape(samples_not_flat, (len0 * len1, len2))
    print('Samples shape after flattening:', samples.shape)

    print(f"Generating corner plot: {directory}/corner_plot.png")
    # Generate the corner plot
    if sampling_method == 'emcee':
        corner.corner(samples[:, :model.erp_dim], labels = labels[:model.erp_dim], quantiles = [0.16, 0.5, 0.84], title_fmt = '.4f', show_titles = True)
        plt.suptitle("E_min = {} MeV, E_max = {} MeV, {} data".format(E_min, E_max, which_data))
        plt.savefig(directory + '/corner_plot.png')
    elif sampling_method == 'ptemcee':
        corner.corner(samples[:, :model.erp_dim + 2], labels = labels[:model.erp_dim + 2], quantiles = [0.16, 0.5, 0.84], title_fmt = '.4f', show_titles = True)
        plt.suptitle("E_min = {} MeV, E_max = {} MeV, {} data".format(E_min, E_max, which_data))
        plt.savefig(directory + '/corner_plot.png')

    # Generate the full corner plot
    corner.corner(samples[:], labels = labels, quantiles = [0.16, 0.5, 0.84], title_fmt = '.4f', show_titles = True)
    plt.suptitle("E_min = {} MeV, E_max = {} MeV, {} data".format(E_min, E_max, which_data))
    plt.savefig(directory + '/full_corner_plot.png')

    # Generate the trace plot
    print(f"Generating the trace plot: {directory}/trace_plot.png")
    generate_trace_plot(samples_not_flat, labels, save_path = directory + '/trace_plot.png')

    # Get the quantiles of the samples
    low, mid, high = np.quantile(samples, [0.16, 0.5, 0.84], axis = 0)
    quants = np.vstack((low, mid, high)).T
    np.savez(directory + '/quantiles.npz', quants)
    print(f"Saving the quantiles: {directory}/quantiles.npz")

    # Plot the cross sections with the median values of the samples
    median_cross_sections(mid, model, directory, config)

    print("Analysis complete. All results saved in directory: {}".format(directory))




def main(config_file):
    """
    A function to run the full analysis based on the provided configuration file.
    """
    if config_file.endswith('.yaml'):
        directory = config_file[:-5]
        split_dir = directory.split('configs/')
        directory = split_dir[0] + split_dir[1]
    else:
        raise ValueError("Config file must be a YAML file ending with .yaml")
    
    stream = open(config_file, 'r')
    config = load(stream, Loader = Loader)

    print(f"Working on automatic analysis in: {directory}")

    # # # Extract the run information from the yaml file
    # Data options
    E_min = float(config['data_options']['E_min'])
    E_max = float(config['data_options']['E_max'])
    which_data = str(config['data_options']['which_data'])

    # Model options
    parameterization = str(config['model_options']['parameterization'])
    use_theory_cov = bool(config['model_options']['use_theory_cov'])
    param_bounds = config['model_options']['params_bounds']
    params_prior = config['model_options']['params_priors']

    # Load the data
    loader = DataLoader(E_min, E_max, which_data)
    data = loader.get_data()
    gauss_prior_f = loader.get_normalization_priors()

    # Initialize the model and get the labels
    labels, model = initialize(parameterization, data, gauss_prior_f, use_theory_cov, param_bounds, params_prior)

    # Process the samples
    process(model, directory, config, labels)



if __name__ == "__main__":
    config_file = sys.argv[1]
    main(config_file)