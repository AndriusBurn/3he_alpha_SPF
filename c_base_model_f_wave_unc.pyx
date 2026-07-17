#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 18 15:32:47 EDT 2025

@author: Andrius Burnelis
"""
cimport numpy as np
cimport cython
from scipy.special.cython_special cimport gamma, psi

import numpy as np
from math import lgamma
from scipy.misc import derivative
from scipy.integrate import quad


cdef class BaseModelF:
    def __init__(BaseModelF self, np.ndarray data, np.ndarray param_prior, np.ndarray norm_prior, bint use_theory_cov):
        ##############################################################################
                    # Unpack the parameters and define useful constants #
        ##############################################################################
        self.data = data # Stored as ['E_lab', 'theta_deg', 'cs/R', 'error', 
                                # 'norm_group', 'int_region', 'k', 'kc', 'eta', 
                                # 'H_real', 'H_imag', 'C0_2', 'C1_2', 'cs_LO']
        self.param_prior = param_prior
        self.norm_prior = norm_prior
        self.use_theory_cov = use_theory_cov

        # Define initial constants and useful parameters
        self.Zb = 2 # Charge number
        self.Zt = 2 # Charge number
        self.mb = 2809.43 # MeV - 3He
        self.mt = 3728.42 # MeV - alpha
        self.mu = (self.mb * self.mt) / (self.mb + self.mt) # Reduced mass
    
        # Set useful constants and variables
        self.alpha = 1 / 137.036 # dimless (fine structure alpha_em)
        self.h_bar_c = 197.327 # MeV fm

        # Store the numerator of Q - the expansion parameter
        self.Q_numerator = self.data[:, 6] # Angular dependence is baked in already
        
        # Set other variables
        self.exp_piece = np.diag(self.data[:, 3]**2)
        self.use_theory_cov = use_theory_cov
        self.cov_matrix = None
        self.inverse_cov_matrix = None
        self.Q_rest = 0.0
        self.lambda_b_norm_scale = 0.0
        self.c_squared_sum = 0.0
        self.c_denom_1 = self.data[:, 13] * self.Q_numerator 
        self.c_denom_2 = self.data[:, 13] * np.square(self.Q_numerator) 


        ##############################################################################
                            # Define the binding energy of the 7Be #
        ##############################################################################
        # Binding energy of 7Be in 3/2- and 1/2- channels
        E_plus = 1.5866 # MeV
        E_minus = 1.1575 # MeV

        # Binding momenta of the 3/2- and 1/2- channels
        self.gamma1_plus = self.square_root(2 * self.mu * E_plus) / self.h_bar_c
        self.gamma1_minus = self.square_root(2 * self.mu * E_minus) / self.h_bar_c 

        # Get the kc's
        self.kc_plus = (self.Zb * self.Zt * self.alpha * (self.mu - E_plus)) / self.h_bar_c
        self.kc_minus = (self.Zb * self.Zt * self.alpha * (self.mu - E_minus)) / self.h_bar_c

        # Define the Sommerfeld parameters
        self.eta_B_plus = self.kc_plus / self.gamma1_plus
        self.eta_B_minus = self.kc_minus / self.gamma1_minus

        # Define the H's
        self.H_plus = psi(self.eta_B_plus) + (1 / (2 * self.eta_B_plus)) - np.log(self.eta_B_plus)
        self.H_minus = psi(self.eta_B_minus) + (1 / (2 * self.eta_B_minus)) - np.log(self.eta_B_minus)
        self.H_prime_plus = self.H_prime_eta(-self.eta_B_plus * (1.j))
        self.H_prime_minus = self.H_prime_eta(-self.eta_B_minus * (1.j))


        ##############################################################################
                    # Define the information of the 7/2- resonance state #
        ##############################################################################
        self.E_R = (4.57 - 1.5876) # MeV (resonance position)
        self.Gamma_R = 0.160 # MeV (width)

        # Define the binding momentum of the resonance
        self.k_R = self.square_root(2 * self.mu * self.E_R) / self.h_bar_c

        # Define the kc of the resonance
        self.kc_R = (self.Zb * self.Zt * self.alpha * (self.mu + self.E_R)) / self.h_bar_c

        # Define the Sommerfeld parameter of the resonance
        self.eta_R = self.kc_R / self.k_R

        # Define the H of the resonance
        self.H_R = psi(1.j * self.eta_R) + (1 / (2 * 1.j * self.eta_R)) - np.log(1.j * self.eta_R)
        self.H_prime_R = self.H_prime_eta(self.eta_R)

        # Define the edges of the resonance window and the indices for c_bar inference
        self.k_W_minus = np.sqrt(2 * self.mu * (self.E_R - (2 * self.Gamma_R))) / self.h_bar_c 
        self.k_W_plus = np.sqrt(2 * self.mu * (self.E_R + (2 * self.Gamma_R))) / self.h_bar_c
        self.indices_kWminus = np.where(np.logical_and(data[:, 6] <= self.k_W_minus, data[:, 6] >= 0.34))[0] # Inference is done in the low energy region, but not low enough that Coulomb dominates
        self.indices_for_c_bar = np.zeros(0, dtype = int)
        used_Es = np.zeros(0, dtype = int) 

        for i in range(0, data[:, 5][self.indices_kWminus].shape[0]):
            if (data[:][self.indices_kWminus][i, 5] == 1) and (data[:][self.indices_kWminus][i, 4] not in used_Es):
                if data[:][self.indices_kWminus][i, 4] == 6: # The measurement at 2.6 MeV was done twice, this is to remove the duplicate
                    continue
                used_Es = np.insert(used_Es, used_Es.shape[0], data[:][self.indices_kWminus][i, 4])
                self.indices_for_c_bar = np.insert(self.indices_for_c_bar, self.indices_for_c_bar.shape[0], i)



        ##############################################################################
        #                               Set the prior params
        ##############################################################################
        # Useful information on the priors:
        # All are centered around 1.0 and the sigmas are:
        # som_f_sigmas = np.array([0.064, 0.076, 0.098, 0.057, 0.045, 0.062,
        #                     0.041, 0.077, 0.063, 0.089])
        # barnard_f_sigma = np.array([0.05])

        # Initialize the hyperparameters
        self.n_c = 2
        self.Tau_0 = 1.5
        self.nu_0 = 1.5
        self.Tau = self.Tau_0
        
        self.nu = self.nu_0 + (self.indices_for_c_bar.shape[0] * self.n_c * 2)
        
        self.param_bounds = param_prior[:, :2]
        self.prior_gauss_params = param_prior[:, 2:]
        self.f_bounds = norm_prior[:, :2]
        self.prior_gauss_f = norm_prior[:, 2:]

        self.bounds = np.concatenate([self.param_bounds, self.f_bounds])
        self.erp_dim = self.param_bounds.shape[0]
        self.norm_dim = self.f_bounds.shape[0]
        self.total_dim = self.bounds.shape[0] + 2

        # Put everything together in one prior
        self.prior_info = np.concatenate([param_prior, norm_prior])


        ##############################################################################
                    # Precompute values used in computing the amplitudes #
        ##############################################################################
        # For r1plus
        self.r1plus_val1 = 2 * self.gamma1_plus**2 * gamma(2 + self.eta_B_plus)**2
        self.r1plus_val2 = 4 * self.kc_plus * self.H_plus
        self.r1plus_val3 = 2.j * self.kc_plus * self.eta_B_plus * (1 - self.eta_B_plus**2) * self.H_prime_plus

        # For r1minus
        self.r1minus_val1 = 2 * self.gamma1_minus**2 * gamma(2 + self.eta_B_minus)**2
        self.r1minus_val2 = 4 * self.kc_minus * self.H_minus
        self.r1minus_val3 = 2.j * self.kc_minus * self.eta_B_minus * (1 - self.eta_B_minus**2) * self.H_prime_minus

        # Legendre polynomials + derivatives
        self.LP1 = np.cos(self.data[:, 1] * (np.pi / 180))
        # self.DLP1 = np.sin(self.data[:, 1] * (np.pi / 180)) ######################################################################################################################################################################################################################################################################################################################################################################################################################################################################################################
        self.DLP1 = np.ones(self.data[:, 0].shape[0])
        self.LP3 = 0.5 * (5 * np.power(np.cos(self.data[:, 1] * (np.pi / 180)), 3) - 3 * np.cos(self.data[:, 1] * (np.pi / 180)))
        self.DLP3 = 0.5 * (15 * np.square(np.cos(self.data[:, 1] * (np.pi / 180))) - 3)

        # Phase terms
        alpha_1 = np.arcsin((self.data[:, 8] / np.sqrt(1 + np.square(self.data[:, 8]))))
        self.phase_1 = np.cos(2 * alpha_1) + (1.j) * np.sin(2 * alpha_1)
        alpha_2 = alpha_1 + np.arcsin((self.data[:, 8] / np.sqrt(4 + np.square(self.data[:, 8]))))
        alpha_3 = alpha_2 + np.arcsin((self.data[:, 8] / np.sqrt(9 + np.square(self.data[:, 8]))))
        self.phase_3 = np.cos(2 * alpha_3) + 1.j * np.sin(2 * alpha_3)

        # For the Coulomb piece
        self.V1 = (1 + self.data[:, 8]**2)
        self.V3 = (1 + self.data[:, 8]**2) * (4 + self.data[:, 8]**2) * (9 + self.data[:, 8]**2)
        
        # ERE1
        self.ERE1_val1 = (self.data[:, 7]**2 + self.data[:, 6]**2) * (self.data[:, 9] + 1.j * self.data[:, 10])
        # f_c
        self.fc_val1 = self.data[:, 6]**2 * self.phase_1 * self.LP1
        # f_i
        self.fi_val1 = self.data[:, 6]**2 * self.phase_1 * self.DLP1

        # For C3_2
        self.C3_2value_cs = self.data[:, 11] * (1 + np.square(self.data[:, 8])) * (4 + np.square(self.data[:, 8])) * (9 + np.square(self.data[:, 8]))

        # ERE3plus
        self.ERE3_plus_val1 = (self.data[:, 6]**6 * (9 + self.data[:, 8]**2) * 
                (4 + self.data[:, 8]**2) * (1 + self.data[:, 8]**2) * 
                (self.data[:, 9] + 1.j * self.data[:, 10]))
        
        # f_c
        self.fc_val2 = np.power(self.data[:, 6], 6) * self.phase_3 * self.LP3
        # f_i
        self.fi_val2 = np.power(self.data[:, 6], 6) * self.phase_3 * self.DLP3 * np.sin(self.data[:, 1] * (np.pi / 180))

        # Set the Rutherford amplitude and cross section
        self.f_r = (-self.data[:, 8] / (2 * self.data[:, 6])) * (
                1 / np.sin((self.data[:, 1] * (np.pi / 180)) / 2)**2)**(1 + (1.j) * self.data[:, 8])
        self.sigma_R = 10 * np.abs(self.f_r)**2



    ##############################################################################
                            # Define Utility Functions #
    ##############################################################################
    def square_root(self, sq_x):
        # Return the square root of x allowing for complex numbers
        if sq_x < 0:
            return 1.j * np.sqrt(np.abs(sq_x)) 
        else:
            return np.sqrt(sq_x)

    def H_prime_eta(self, eta_x):
        # Obtain the derivative of H with respect to eta
        return derivative(self.H_of_eta, eta_x, dx = 1e-10)

    def H_of_eta(self, H_x):
        # This is the functional form of H(eta), now handles array types
        if type(H_x) == np.ndarray:
            sol = np.zeros_like(H_x, dtype = np.complex128)
            for i in range(0, H_x.shape[0]):
                sol[i] = (psi(1.j * H_x[i]) + 1 / (2 * 1.j * H_x[i]) - np.log(1.j * H_x[i]))
            return sol
        else:
            return (psi(1.j * H_x) + 1 / (2 * 1.j * H_x) - np.log(1.j * H_x))

    def E_cm(self, E_lab):
        # Convert energy from lab frame to CM frame
        return ((2 * self.mt) / (self.mt + self.mb +
                        self.sqrt(((self.mt + self.mb)**2) +
                        2 * self.mt * E_lab))) * E_lab

    ##############################################################################
                                # End Utility Functions #
    ##############################################################################



    ##############################################################################
                # Define conversion functions for the parameters #
    ##############################################################################
    def get_r1plus(self, C1plus, P1plus):
        return np.real(-self.r1plus_val1 / C1plus + (P1plus * self.gamma1_plus**2) + (self.r1plus_val2) + (self.r1plus_val3))

    def get_r1minus(self, C1minus, P1minus):
        return np.real(-self.r1minus_val1 / C1minus + (P1minus * self.gamma1_minus**2) + (self.r1minus_val2) + (self.r1minus_val3))

    def get_A1plus(self, r1plus, P1plus):
        return - (r1plus * self.gamma1_plus**2) / 2 + (0.25 * P1plus * self.gamma1_plus**4) + (
            2 * self.kc_plus * (self.gamma1_plus**2 - self.kc_plus**2)) * self.H_plus

    def get_A1minus(self, r1minus, P1minus):
        return - (r1minus * self.gamma1_minus**2) / 2 + (0.25 * P1minus * self.gamma1_minus**4) + (
            2 * self.kc_minus * (self.gamma1_minus**2 - self.kc_minus**2)) * self.H_minus

    def get_A3plus(self, r3plus, P3plus):
        return (r3plus * self.k_R**2) / 2 + (0.25 * P3plus * self.k_R**4) - (2 * self.data[:, 7] / 36 * self.k_R**6 * 
            (1 + np.square(self.data[:, 7] / self.k_R)) * (4 + np.square(self.data[:, 7] / self.k_R)) * (9 + np.square(self.data[:, 7] / self.k_R)) *
            self.H_of_eta(self.data[:, 7] / self.k_R).real)

    ##############################################################################
                    # End conversion functions for the parameters #
    ##############################################################################

    def rutherford(self):
        """
        Returns the Rutherford cross section at the lab energies and the angles of the data.
        """
        # Convert theta to radians
        theta_rad = self.data[:, 1] * (np.pi / 180)

        # Get Rutherford amplitude
        f_r = (-self.data[:, 8] / (2 * self.data[:, 6])) * (
            1 / np.square(np.sin(theta_rad / 2)))**(1 + (1.j) * self.data[:, 8])
        
        # Convert to mb
        sigma_R = 10. * np.square(np.abs(f_r))
        return sigma_R



    def set_cov_matrix(self, c_bar_squared, Lambda_B): 
        """
        Constructs and sets the covariance matrix. 
        This also sets the normalization of the log-likelihood.
        """
        raise NotImplementedError("This method needs to be implemented in the subclass!")



    def cs_theory(self, params, order): 
        """
        This is only a placeholder for the actual theory calculation.
        Needs implemented in the subclass.
        """
        raise NotImplementedError("This method needs to be implemented in the subclass!")



    def chi_squared(self, theory, norm):
        """
        Returns the chi squared and the residual when given theory, data, and norm.
        """
        theory = np.asarray(theory)
        r = norm * theory - self.data[:, 2]
        try:
            chi_2 = np.dot(r.T, np.linalg.solve(self.cov_matrix, r))
            return chi_2, r
        except np.linalg.LinAlgError as e:
            print('Singular covariance matrix:')
            print(self.cov_matrix)
            return np.inf, r



    def gaussian(self, gauss_pos, center, width):
        """
        Defines the form and normalization of a Gaussian.
        """
        pdf = (1 / (width * np.sqrt(2 * np.pi))) * (
            np.exp(-0.5 * np.square((gauss_pos - center) / width)))
        return pdf



    def lp_gauss(self, params, center, sigma, bounds):
        """
        Defines the Gaussian prior probability distribution.
        """
        params_min = min(bounds)
        params_max = max(bounds)
        if np.logical_and(params_min <= params, params <= params_max).all():
            log_prior_gauss = float(np.log(self.gaussian(params, center, sigma)))
            return log_prior_gauss
        else:
            print('Improper Bounds (Log Prior Gaussian)')
            return -np.inf



    def log_prior_params(self, parameters):
        """
        Computes the log-prior of a given set of ERPs and normalization coefficients.
        """
        # Cast the parameters to an array
        parameters = np.array(parameters)

        # If all the parameters fall within the bounds of the prior, compute the prior
        if np.logical_and(self.prior_info[:, 0] <= parameters, parameters <= self.prior_info[:, 1]).all():
            log_p = 0.0

            # Sum over all the contributions to the prior
            for i in range(0, self.total_dim - 2):
                center, sigma = self.prior_info[i, 2:]
                log_p += self.lp_gauss(parameters[i], center, sigma, self.prior_info[i, :2])

            return log_p
        else:
            return -np.inf



    def get_c_squared_sum(self, Lambda_B, c1_tildes, c2_tildes): 
        """
        Returns the sum of the squares of the c values.
        """
        return np.sum(((np.conjugate(c1_tildes) * c1_tildes) * Lambda_B**2) + ((np.conjugate(c2_tildes) * c2_tildes) * Lambda_B**4)).real



    def prior_Lambda_B(self, Lambda_B):
        """
        Prior for Lambda_B
        Truncated Gaussian with lower bound being defined by the maximum value in the numerator of Q, upper bound is 4.0.
        Mean: 1.0, sigma: 0.7
        """
        if Lambda_B > np.max(self.Q_numerator): # and Lambda_B <= 4.0:
            return 1 / (np.sqrt(2 * np.pi) * 0.7) * np.exp(-np.square((Lambda_B - 1.0)) / (2 * 0.7**2))
        else:
            return 0



    def get_Tau(self, Lambda_B, c1_tildes, c2_tildes):
        """
        Returns the value of Tau given Lambda_B and a set of c_tildes.
        """
        return np.sqrt((self.nu_0 * self.Tau_0**2 + self.get_c_squared_sum(Lambda_B, c1_tildes, c2_tildes)) / self.nu)



    def log_unnorm_Lambda_B(self, Lambda_B, c1_tildes, c2_tildes):
        """
        This is the unnormalized prior on Lambda_B following equation A55 of Jordans paper "Quantifying correlated truncation errors in effective field theory" (2019)
        """
        # The factor of 3 in the (3 * 2 * self.indices_for_c_bar.shape[0]) is from the product of 2 * 1 * 0 in the exponent of Q
        # The factor of 2 is from how we are using the s and p waves as 2 observations
        return ((np.log(self.prior_Lambda_B(Lambda_B)) 
                - self.nu * np.log(self.get_Tau(Lambda_B, c1_tildes, c2_tildes)) 
                + (3 * 2 * self.indices_for_c_bar.shape[0]) * np.log(Lambda_B))) 



    def exp_log_unnorm_Lambda_B(self, Lambda_B, c1_tildes, c2_tildes):
        """
        This returns the exponential of the unnormalized intermediate-prior on Lambda_B and is used to normalize.
        """
        return np.exp(self.log_unnorm_Lambda_B(Lambda_B, c1_tildes, c2_tildes))



    def log_prior_Lambda_B(self, Lambda_B, c1_tildes, c2_tildes):
        """
        Returns the normalized log prior for Lambda_B. This function integrates the scaled unnormalized prior for
        Lambda_B to obtain the normalization coefficient.
        """
        A = quad(self.exp_log_unnorm_Lambda_B, np.max(self.Q_numerator) + 0.00001, 6, args = (c1_tildes, c2_tildes))[0]
        if A == 0.0 or self.prior_Lambda_B(Lambda_B) == 0.0:
            return -np.inf
        else:
            return self.log_unnorm_Lambda_B(Lambda_B, c1_tildes, c2_tildes) - np.log(A)



    def log_prior_c_bar_squared(self, c_bar_squared, Tau):
        """
        The prior for c_bar^2 is the scaled inverse chi^2 distribution. This function returns the log of it.
        """
        return ((self.nu / 2) * np.log(self.nu * Tau**2 / 2) - lgamma(self.nu / 2) -
                (1 + self.nu / 2) * np.log(c_bar_squared) - (self.nu * Tau**2 / (2 * c_bar_squared)))



    def log_prior(self, parameters):
        """
        Computes log prior. 
        Returns log[ P(c_bar^2 | Lambda_B, theta, I) P(Lambda_B | theta, I) P(theta | I) ]
        """
        # Cast the paramters to an array
        parameters = np.array(parameters)

        # Unpack the parameters
        c_bar_squared = parameters[0]
        Lambda_B = parameters[1]
        params = parameters[2:int(2 + self.erp_dim)]
        params_f = parameters[int(2 + self.erp_dim):]

        # c_bar^2 and Lambda_B must be positive nonzero (small values threaten a singular covariance matrix)
        # and c_bar^2 needs to be not too large (5 is excessive but allows for the sampler to explore larger c_bar^2s)
        if (c_bar_squared <= 0.001) or (Lambda_B <= 0.001) or (c_bar_squared >= 10):
            return -np.inf

        # # # # # P(theta | I) # # # # # 
        params_log_prior = self.log_prior_params(np.concatenate([params, params_f]))

        # Get the c_tildes (c_ns without the Lambda_B dependency)
        c1_tildes, c2_tildes = self.get_ctildes(params)

        lambda_b_log_prior = self.log_prior_Lambda_B(Lambda_B, c1_tildes, c2_tildes)

        # # # # # P(c_bar^2 | Lambda_B, theta, I) # # # # # 
        self.Tau = self.get_Tau(Lambda_B, c1_tildes, c2_tildes)
        c_bar_squared_log_prior = self.log_prior_c_bar_squared(c_bar_squared, self.Tau)

        # Combine the sum of log pieces
        return params_log_prior + lambda_b_log_prior + c_bar_squared_log_prior



    def log_likelihood(self, parameters): ##########################################################################################################################################################################################################################################
        """
        Returns the log-likelihood of the parameters.
        """
        # Cast the paramters to an array
        parameters = np.array(parameters)

        # Unpack the parameters
        c_bar_squared = parameters[0]
        Lambda_B = parameters[1]
        params = parameters[2:int(2 + self.erp_dim)]
        params_f = parameters[int(2 + self.erp_dim):]

        # c_bar^2 and Lambda_B must be positive nonzero (small values threaten a singular covariance matrix)
        if (c_bar_squared <= 0.001) or (Lambda_B <= max(self.Q_numerator)):
            return -np.inf
        
        # Construct the covariance matrix
        self.set_cov_matrix(c_bar_squared, Lambda_B, params)

        # Perform model evaluations for y2s and get normalizations
        y2s = self.cs_theory(params, order = 2)
        norm = params_f[self.data[:, 4].astype(int)]

        # Compute the chi squared
        chi2 = self.chi_squared(y2s, norm)[0]

        return -0.5 * chi2 + self.Q_rest



    def log_posterior(self, parameters):
        """
        Returns the log-posterior of a set of parameters.
        """
        return self.log_prior(parameters) + self.log_likelihood(parameters)



    def get_total_dim(self):
        # Returns the total dimension of the model
        return self.total_dim

    def get_erp_dim(self):
        # Returns the dimension of the erps
        return self.erp_dim
    
    def get_norm_dim(self):
        # Returns the dimension of the normalization parameters
        return self.norm_dim

    def get_bounds(self):
        # Returns the parameter and normalization bounds
        return self.bounds

    def get_H_prime_plus(self):
        # Returns the derivative of H with respect to eta
        return self.H_prime_plus

    def get_Q_rest(self):
        # Returns the normalization of the log-likelihood
        return self.Q_rest

def main():
    pass

if __name__ == "__main__":
    main()