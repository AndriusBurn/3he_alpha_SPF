#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 17:47:10 EDT 2024

@author: Andrius Burnelis
"""
import numpy as np
import sys; sys.path.append('./')
import ptemcee, time
from scipy.stats import truncnorm
from scipy.special import gamma

def get_c_bar_squared_start_pos(nu_0 : float, tau_0 : float, min_bound : float, max_bound: float) -> float:
    finished = False
    while not finished:
        x = np.random.uniform(min_bound, max_bound)
        prob = (nu_0 * tau_0**2 / 2)**(nu_0 / 2) * np.exp(-nu_0 * tau_0**2 / (2 * x)) / (gamma(nu_0 / 2) * (np.power(x, 1 + nu_0/2)))
        if np.random.uniform(min_bound, max_bound) < prob:
            finished = True
            return x



def run(model, n_burn : int, n_step : int, n_temps_low : int, n_temps_high : int, save_dir : str, config : dict):
    # Set the save name
    save_name = save_dir + '/samples.npz'

    parameterization = str(config['model_options']['parameterization'])

    # # # # Set up the MCMC parameters (walkers, betas, etc...)
    n_walkers = int(2 * model.total_dim)
    temps_low = np.array([2**(i / 8) for i in range(0, n_temps_low)])
    temps_high = np.array([np.sqrt(2)**i for i in range(0, n_temps_high)])
    temps = np.concatenate((temps_low, temps_high[temps_high > max(temps_low)]))
    n_temps = temps.shape[0]
    betas = 1 / temps

    if parameterization.startswith('sim_'):
        # # # Initialize the starting samples (according to the prior)
        # For the ERPs + norms
        starting_samples = np.zeros((n_temps, n_walkers, model.total_dim))
        for k in range(0, n_temps):
            for j in range(0, n_walkers):
                for l in range(2, model.total_dim):
                    min_bound, max_bound, mu, sigma = model.prior_info[l - 2]
                    lower = (min_bound - mu) / sigma
                    upper = (max_bound - mu) / sigma
                    starting_samples[k, j, l] = truncnorm.rvs(lower, upper, loc = mu, scale = sigma)

        # For c_bar^2 and Lambda_B
        for k in range(0, n_temps):
            for j in range(0, n_walkers):
                generating_starting_pos = True
                while generating_starting_pos:
                    tmp1 = get_c_bar_squared_start_pos(model.nu_0, model.Tau_0, 0.001, 4) # Stricter starting positions for c_bar^2
                    tmp2 = np.random.normal(1.5, 0.025)

                    if tmp1 > 0.001 and tmp2 > np.max(model.Q_numerator):
                        starting_samples[k, j, 0] = tmp1
                        starting_samples[k, j, 1] = tmp2
                        generating_starting_pos = False
    else:
        # Initialize the starting samples (according to the prior)
        starting_samples = np.zeros((n_temps, n_walkers, model.total_dim))
        for k in range(0, n_temps):
            for j in range(0, n_walkers):
                for l in range(0, model.total_dim):
                    min_bound, max_bound, mu, sigma = model.prior_info[l]
                    lower = (min_bound - mu) / sigma
                    upper = (max_bound - mu) / sigma
                    starting_samples[k, j, l] = truncnorm.rvs(lower, upper, loc = mu, scale = sigma)

    # # # # Initialize the sampler
    sampler = ptemcee.Sampler(n_walkers, model.total_dim, model.log_likelihood, model.log_prior, n_temps, betas = betas)

    # # # # Run the burn-in and sample
    count = 0
    sys.stdout.write('******************** Getting Samples (burn-in: {}) {} ********************\n'.format(n_burn, time.ctime()))
    for p, lnprob, lnlike in sampler.sample(starting_samples, iterations = n_burn):
        count += 1
        bar_len = 60
        filled_len = int(round(bar_len * count / float(n_burn)))
        percents = round(100.0 * count / float(n_burn), 1)
        bar = '█' * filled_len + '-' * (bar_len - filled_len)
        sys.stdout.write('[%s] %s%s ...%s\r' % (bar, percents, '%', ''))
        sys.stdout.flush()

    sampler.reset()

    with open(save_dir + '/READ_ME.txt', 'a') as f:
            f.write('Finished burn in - Starting run at {}\n'.format(time.ctime()))

    count = 0
    sys.stdout.write('******************** Getting Samples (steps: {}) {} ********************\n'.format(n_step, time.ctime()))
    for p, lnprob, lnlike in sampler.sample(p, iterations = n_step):
        count += 1
        bar_len = 60
        filled_len = int(round(bar_len * count / float(n_step)))
        percents = round(100.0 * count / float(n_step), 1)
        bar = '█' * filled_len + '-' * (bar_len - filled_len)
        sys.stdout.write('[%s] %s%s ...%s\r' % (bar, percents, '%', ''))
        sys.stdout.flush()
    sys.stdout.write('\n')

    # Save the samples
    pt_samples = sampler.chain
    np.savez(save_name, pt_samples)

    with open(save_dir + '/READ_ME.txt', 'a') as f:
            f.write('Finished run at {}\n'.format(time.ctime()))

    sys.stdout.write('Saved run to {}\n'.format(save_name))



def main():
    pass



if __name__ == "__main__":
    main()