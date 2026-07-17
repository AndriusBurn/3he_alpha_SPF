#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 17:09:28 EDT 2024

@author: Andrius Burnelis
"""
import os, time, sys; sys.path.append('./')
from data_loader import DataLoader
from yaml import load, Loader
import ptemcee_runner
from full_analysis import process
from set_model import initialize


def main(config_dir : str):
    # Get all the yaml files in the directory
    yaml_files = []
    for root, dirs, files in os.walk(config_dir):
        for file in files:
            if file.endswith(".yaml"):
                yaml_files.append(os.path.join(root, file))

    # Get a directory name for each run
    root_dir = config_dir.split('configs')[0]
    save_dirs = [root_dir + yaml_files[i].split('/')[-1].split('.')[0] for i in range(len(yaml_files))]

    # Loop over the yaml files
    for i in range(0, len(yaml_files)):
        # Load the yaml file and get the save directory
        stream = open(yaml_files[i], 'r')
        config = load(stream, Loader = Loader)
        save_dir = save_dirs[i]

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
        
        # Sampler options
        n_burn = int(config['sampling_options']['n_burn'])
        n_steps = int(config['sampling_options']['n_steps'])
        method = str(config['sampling_options']['method'])
        if config['sampling_options']['n_temps_low'] is not None:
            n_temps_low = int(config['sampling_options']['n_temps_low'])
        else:
            n_temps_low = None
        if config['sampling_options']['n_temps_high'] is not None:
            n_temps_high = int(config['sampling_options']['n_temps_high'])
        else:
            n_temps_high = None

        # Run comment
        comment = str(config['comment'])

        # Set up the run directory
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Load the data
        loader = DataLoader(E_min, E_max, which_data)
        data = loader.get_data()
        gauss_prior_f = loader.get_normalization_priors()

        # Set up the model
        labels, model = initialize(parameterization, data, gauss_prior_f, use_theory_cov, param_bounds, params_prior)

        # Set up the README file
        with open(save_dir + '/READ_ME.txt', '+w') as f:
            f.write("Run Information\n")
            f.write("Sampler choice: {}\n".format(method))
            f.write("Choice of model: {}\n".format(parameterization))
            f.write("Number of temps: {} low, {} high\n".format(n_temps_low, n_temps_high))
            f.write("Analyzing {} data with E_min {} MeV and E_max {} MeV\n".format(which_data, E_min, E_max))
            f.write("Theory covariance: {}\n\nCustom Prior Bounds: \n{}\n\nCustom Prior Params: \n{}\n\n".format(use_theory_cov, param_bounds, params_prior))
            f.write("Run with {} steps, {} burn in and {} walkers.\n".format(n_steps, n_burn, (2 * model.total_dim)))
            f.write("Custom comment: \n{}\n".format(comment))
            f.write("Run started at: {}\n".format(time.ctime()))

        # Determine which sampler to run
        if method == 'ptemcee':
            ptemcee_runner.run(model, n_burn, n_steps, n_temps_low, n_temps_high, save_dir, config)
        else:
            raise ValueError('Invalid method. Please choose either emcee or ptemcee.')

        # Now that the sampler has run, analyse the samples it just produced and save the results
        process(model, save_dir, config, labels)



if __name__ == "__main__":
    config_dir = sys.argv[1]
    main(config_dir)