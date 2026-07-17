#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 24 12:44:51 EST 2025

@author: Andrius Burnelis
"""
cimport numpy as np
cimport cython
from scipy.special.cython_special cimport gamma, psi
cimport c_base_model_f_wave_unc

import c_base_model_f_wave_unc
import numpy as np



cdef class F_Wave_Fitted_A3r3minus(c_base_model_f_wave_unc.BaseModelF):
    """
    This model includes information about the p-wave bound states, and the 7/2- resonance state. The parameters A3- and r3- were
    fit to reproduce Boykin phase shifts in the kinematic region of interest. This also includes an uncertainty model for the 
    f-wave parameters.
    """
    cdef np.ndarray f_c, f_i, K_0, K_1_plus, K_1_minus,
    cdef np.ndarray ERE_0, ERE_1_plus, ERE_1_minus
    cdef np.ndarray cs, cs_R, cs_ratio
    cdef np.ndarray f_c0, f_c1, f_c3, f_i1, f_i3
    cdef float A0, r0, C1plus, P1plus, C1minus, P1minus
    cdef float r1plus, r1minus, A1plus, A1minus, A3plus_val1, A3plus, kR, r3plus, P3plus
    cdef public float A3minus, r3minus
    cdef np.ndarray fc0_0, fc0_1, fc0_2, fc1_0, fc1_1, fc1_2

    def __init__(self, data, param_prior, norm_prior, use_theory_cov):
        super().__init__(data, param_prior, norm_prior, use_theory_cov)
        # Stored as ['E_lab', 'theta_deg', 'cs/R', 'error', 
        #                'norm_group', 'int_region', 'k', 'kc', 'eta', 
        #                'H_real', 'H_imag', 'C0_2', 'C1_2', 'cs_LO']

        # Initialize internal amplitude variables
        self.f_c0 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_c1 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_c3 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_i1 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_i3 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_c = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_i = np.zeros(self.data.shape[0], dtype = np.complex128)

        # # Set the parameters fit from the Boykin phase shifts
        self.A3minus = 1 / -108.28200602356391
        self.r3minus = 0.0725250625122054


    def cs_theory(self, params, order):
        """
        This method utilizes the existence of a bound state, the asymptotic normalization coefficients,
        and the 7/2- (denoted 3+) resonance state to compute the theoretical cross section at the energies and 
        angles where we have data. For this version of the code, we will ignore the 3- channel.

        NOTE: C1+/- is really (C1+/-)^2 since we are sampling C1 squared
        """
        # Extract the parameters from params
        A0, r0, C1plus, P1plus, C1minus, P1minus, r3plus, P3plus = params

        # Convert C1+/- to r1+/- and compute A1+/- and A3+ based on bound/resonance state conditions
        r1plus = self.get_r1plus(C1plus, P1plus)
        r1minus = self.get_r1minus(C1minus, P1minus)
        A1plus = self.get_A1plus(r1plus, P1plus)
        A1minus = self.get_A1minus(r1minus, P1minus)
        A3plus = self.get_A3plus(r3plus, P3plus)
        A3minus = self.A3minus
        r3minus = self.r3minus

        # Set the parameterization based on the order of the calculation 
        if order == 0:
            # All parameters switched off
            A0 = 0.0 # S-wave
            r0 = 0.0
            A1plus = 0.0 # P-wave
            r1plus = 0.0
            P1plus = 0.0
            A1minus = 0.0
            r1minus = 0.0
            P1minus = 0.0
            A3plus = 0.0 # F-wave
            r3plus = 0.0
            P3plus = 0.0
            A3minus = 0.0
            r3minus = 0.0
        elif order == 1:
            A0 = 0.0 # S-wave
            r1plus = 0.0 # P-wave
            r1minus = 0.0
            A3plus = 0.0 # F-wave
            r3plus = 0.0
            P3plus = 0.0
            A3minus = 0.0
            r3minus = 0.0
        elif order == 2:
            # Include all the parameters
            pass

        # Get the partial wave amplitudes
        f_c0 = self.get_fc0(A0, r0)
        f_c1 = self.get_fc1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_c3 = self.get_fc3(A3plus, r3plus, P3plus, A3minus, r3minus)
        f_i1 = self.get_fi1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_i3 = self.get_fi3(A3plus, r3plus, P3plus, A3minus, r3minus)

        # Combine the amplitudes 
        f_c = self.f_r + f_c0 + f_c1 + f_c3
        f_i = f_i1 + f_i3

        # Compute the cross section and scale to Rutheford. The factor of 10 converts to mb
        sigma = 10 * (np.abs(f_c)**2 + np.abs(f_i)**2)
        sigma_ratio = sigma / self.sigma_R
        return sigma_ratio

    

    def get_fc0(self, A0, r0):
        """
        Get the s-wave spin preserving amplitude.
        """
        cot_delta_0_minus_i = 1 / (self.data[:, 11] * self.data[:, 6]) * (-A0 + 0.5 * r0 * self.data[:, 6]**2 - 
                2 * self.data[:, 7] * (self.data[:, 9] + 1.j * self.data[:, 10]))

        return 1 / (self.data[:, 6] * cot_delta_0_minus_i)



    def get_fc1(self, A1plus, r1plus, P1plus, A1minus, r1minus, P1minus):
        """
        Get the p-wave spin preserving amplitude.
        """
        cot_delta_1_plus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1plus + 0.5 * r1plus * self.data[:, 6]**2 + 0.25 * P1plus * self.data[:, 6]**4
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))
        cot_delta_1_minus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1minus + 0.5 * r1minus * self.data[:, 6]**2 + 0.25 * P1minus * self.data[:, 6]**4 
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))

        return ((1 / self.data[:, 6]) * self.phase_1 * self.LP1 * 
                    (2 / cot_delta_1_plus_minus_i + 1 / cot_delta_1_minus_minus_i))



    def get_fc3(self, A3plus, r3plus, P3plus, A3minus, r3minus):
        """
        Get the f-wave spin preserving amplitude.
        """
        cot_delta_3_plus_minus_i = (1 / (self.data[:, 6]**7 * self.V3 * self.data[:, 11])) * (
            36 * (-A3plus + 0.5 * r3plus * self.data[:, 6]**2 + 0.25 * P3plus * self.data[:, 6]**4)
            - 2 * self.data[:, 7] * self.data[:, 6]**6 * self.V3 * (self.data[:, 9] + 1.j * self.data[:, 10]))

        cot_delta_3_minus_minus_i = (1 / (self.data[:, 6]**7 * self.V3 * self.data[:, 11])) * (
            36 * (-A3minus + 0.5 * r3minus * self.data[:, 6]**2)
            - 2 * self.data[:, 7] * self.data[:, 6]**6 * self.V3 * (self.data[:, 9] + 1.j * self.data[:, 10]))

        return ((1 / self.data[:, 6]) * self.phase_3 * self.LP3 * 
                    (4 / cot_delta_3_plus_minus_i + 3 / cot_delta_3_minus_minus_i))



    def get_fi1(self, A1plus, r1plus, P1plus, A1minus, r1minus, P1minus):
        """
        Get the p-wave spin inverting amplitude.
        """
        cot_delta_1_plus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1plus + 0.5 * r1plus * self.data[:, 6]**2 + 0.25 * P1plus * self.data[:, 6]**4
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))
        cot_delta_1_minus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1minus + 0.5 * r1minus * self.data[:, 6]**2 + 0.25 * P1minus * self.data[:, 6]**4 
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))

        return ((1 / self.data[:, 6]) * self.phase_1 * np.sin(self.data[:, 1] * np.pi / 180) * self.DLP1 * 
                    (1 / cot_delta_1_minus_minus_i - 1 / cot_delta_1_plus_minus_i))



    def get_fi3(self, A3plus, r3plus, P3plus, A3minus, r3minus):
        """
        Get the f-wave spin inverting amplitude.
        """
        cot_delta_3_plus_minus_i = (1 / (self.data[:, 6]**7 * self.V3 * self.data[:, 11])) * (
            36 * (-A3plus + 0.5 * r3plus * self.data[:, 6]**2 + 0.25 * P3plus * self.data[:, 6]**4)
            - 2 * self.data[:, 7] * self.data[:, 6]**6 * self.V3 * (self.data[:, 9] + 1.j * self.data[:, 10]))

        cot_delta_3_minus_minus_i = (1 / (self.data[:, 6]**7 * self.V3 * self.data[:, 11])) * (
            36 * (-A3minus + 0.5 * r3minus * self.data[:, 6]**2)
            - 2 * self.data[:, 7] * self.data[:, 6]**6 * self.V3 * (self.data[:, 9] + 1.j * self.data[:, 10]))

        return ((1 / self.data[:, 6]) * self.phase_3 * np.sin(self.data[:, 1] * np.pi / 180) * self.DLP3 * 
                    (1 / cot_delta_3_minus_minus_i - 1 / cot_delta_3_plus_minus_i))


    def get_ctildes(self, params):
        """
        Computes the c_tilde values from the amplitudes.
        """
        # Extract the parameters from params
        A0, r0, C1plus, P1plus, C1minus, P1minus, r3plus, P3plus = params

        # Convert C1+/- to r1+/- and compute A1+/- and A3+ based on bound/resonance state conditions
        r1plus = self.get_r1plus(C1plus, P1plus)
        r1minus = self.get_r1minus(C1minus, P1minus)
        A1plus = self.get_A1plus(r1plus, P1plus)
        A1minus = self.get_A1minus(r1minus, P1minus)

        # Get the partial wave amplitudes
        fc0_0 = self.get_fc0(0, 0)
        fc0_1 = self.get_fc0(0, r0)
        fc0_2 = self.get_fc0(A0, r0)
        fc1_0 = self.get_fc1(0, 0, 0, 0, 0, 0)
        fc1_1 = self.get_fc1(A1plus, 0, P1plus, A1minus, 0, P1minus)
        fc1_2 = self.get_fc1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)

        # The s-wave c_tildes
        c01_tilde = ((fc0_1 - fc0_0) / (fc0_0 * self.Q_numerator))[self.indices_kWminus][self.indices_for_c_bar]
        c02_tilde = ((fc0_2 - fc0_1) / (fc0_0 * np.square(self.Q_numerator)))[self.indices_kWminus][self.indices_for_c_bar]

        # The p-wave c_tildes
        c11_tilde = ((fc1_1 - fc1_0) / (fc1_0 * self.Q_numerator))[self.indices_kWminus][self.indices_for_c_bar]
        c12_tilde = ((fc1_2 - fc1_1) / (fc1_0 * np.square(self.Q_numerator)))[self.indices_kWminus][self.indices_for_c_bar]

        c1_tildes = np.concatenate([c01_tilde, c11_tilde])
        c2_tildes = np.concatenate([c02_tilde, c12_tilde])

        return c1_tildes, c2_tildes


    def set_cov_matrix(self, c_bar_squared, Lambda_B, params):
        """
        Set the covariance matrix. Sigma_jk = Delta_sigma_j (outer product) Delta_sigma_k
        """
        # Extract the parameters from params
        A0, r0, C1plus, P1plus, C1minus, P1minus, r3plus, P3plus = params

        # Convert C1+/- to r1+/- and compute A1+/- and A3+ based on bound/resonance state conditions
        r1plus = self.get_r1plus(C1plus, P1plus)
        r1minus = self.get_r1minus(C1minus, P1minus)
        A1plus = self.get_A1plus(r1plus, P1plus)
        A1minus = self.get_A1minus(r1minus, P1minus)
        A3plus = self.get_A3plus(r3plus, P3plus)
        A3minus = self.A3minus
        r3minus = self.r3minus

        # Get the partial wave amplitudes
        f_c0 = self.get_fc0(A0, r0)
        f_c1 = self.get_fc1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_c3 = self.get_fc3(A3plus, r3plus, P3plus, A3minus, r3minus)
        f_i1 = self.get_fi1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_i3 = self.get_fi3(A3plus, r3plus, P3plus, A3minus, r3minus)

        # Combine the amplitudes
        f_c = self.f_r + f_c0 + f_c1 + f_c3
        f_i = f_i1 + f_i3

        # Set useful variables
        Q_tilde = self.data[:, 6]**6 / (6 * Lambda_B**4 * self.k_R**2)
        inner_prefactor = self.k_W_minus**6 / (2 * self.k_R**2 * (self.k_W_minus**4 + self.k_W_minus**2 * self.k_R**2 + self.k_R**4))
        Q_tilde_inner = (self.data[:, 6]**4 + self.data[:, 6]**2 * self.k_R**2 + self.k_R**4) / (3 * Lambda_B**4)
        above_prefactor = (self.k_W_minus**6 / self.k_W_plus**6) * (
            (self.k_W_plus**4 + self.k_W_plus**2 * self.k_R**2 + self.k_R**4) / 
            (self.k_W_minus**4 + self.k_W_minus**2 * self.k_R**2 + self.k_R**4))

        # Compute the vector of Delta_sigma_j
        Delta_sigma_lower = np.where(self.data[:, 6] <= self.k_W_minus, 2 * np.sqrt(c_bar_squared) * 
                (np.conjugate(f_c) * ((self.Q_numerator / Lambda_B)**3 * (f_c0 + f_c1) + Q_tilde * f_c3)
                + np.conjugate(f_i) * ((self.Q_numerator / Lambda_B)**3 * f_i1 + Q_tilde * f_i3)).real, np.nan)
        Delta_sigma_inner = np.where(np.logical_and(self.data[:, 6] > self.k_W_minus, self.data[:, 6] < self.k_W_plus), 2 * np.sqrt(c_bar_squared) * 
                (np.conjugate(f_c) * ((self.Q_numerator / Lambda_B)**3 * (f_c0 + f_c1) + (inner_prefactor * Q_tilde_inner) * f_c3)
                + np.conjugate(f_i) * ((self.Q_numerator / Lambda_B)**3 * f_i1 + (inner_prefactor * Q_tilde_inner) * f_i3)).real, np.nan)
        Delta_sigma_upper = np.where(self.data[:, 6] > self.k_W_plus, 2 * np.sqrt(c_bar_squared) * 
                (np.conjugate(f_c) * ((self.Q_numerator / Lambda_B)**3 * (f_c0 + f_c1) + (above_prefactor * Q_tilde) * f_c3)
                + np.conjugate(f_i) * ((self.Q_numerator / Lambda_B)**3 * f_i1 + (above_prefactor * Q_tilde) * f_i3)).real, np.nan)

        # Concatenate the piecewise vectors
        Delta_sigma = np.concatenate([arr[~np.isnan(arr)] for arr in [Delta_sigma_lower, Delta_sigma_inner, Delta_sigma_upper]])

        # Compute the covariance matrix via the outer product
        cov_theory = np.outer(Delta_sigma, Delta_sigma)

        # Combine with the experimental covariance matrix
        if self.use_theory_cov:
            self.cov_matrix = cov_theory + self.exp_piece
        else:
            self.cov_matrix = self.exp_piece

        # Compute the log determinant of the covariance matrix for the likelihood
        slog_det = np.linalg.slogdet(self.cov_matrix)
        self.Q_rest = -0.5 * (np.log(2 * np.pi) + (np.log(slog_det[0]) + slog_det[1]))














cdef class F_Wave_no_5_2_minus(c_base_model_f_wave_unc.BaseModelF):
    """
    This model includes information about the p-wave bound states, and the 7/2- resonance state. The parameters A3- and r3- were
    fit to reproduce Boykin phase shifts in the kinematic region of interest. This also includes an uncertainty model for the 
    f-wave parameters.
    """
    cdef np.ndarray f_c, f_i, K_0, K_1_plus, K_1_minus,
    cdef np.ndarray ERE_0, ERE_1_plus, ERE_1_minus
    cdef np.ndarray cs, cs_R, cs_ratio
    cdef np.ndarray f_c0, f_c1, f_c3, f_i1, f_i3
    cdef float A0, r0, C1plus, P1plus, C1minus, P1minus
    cdef float r1plus, r1minus, A1plus, A1minus, A3plus_val1, A3plus, kR, r3plus, P3plus
    cdef np.ndarray fc0_0, fc0_1, fc0_2, fc1_0, fc1_1, fc1_2

    def __init__(self, data, param_prior, norm_prior, use_theory_cov):
        super().__init__(data, param_prior, norm_prior, use_theory_cov)
        # Stored as ['E_lab', 'theta_deg', 'cs/R', 'error', 
        #                'norm_group', 'int_region', 'k', 'kc', 'eta', 
        #                'H_real', 'H_imag', 'C0_2', 'C1_2', 'cs_LO']

        # Initialize internal amplitude variables
        self.f_c0 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_c1 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_c3 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_i1 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_i3 = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_c = np.zeros(self.data.shape[0], dtype = np.complex128)
        self.f_i = np.zeros(self.data.shape[0], dtype = np.complex128)


    def cs_theory(self, params, order):
        """
        This method utilizes the existence of a bound state, the asymptotic normalization coefficients,
        and the 7/2- (denoted 3+) resonance state to compute the theoretical cross section at the energies and 
        angles where we have data. For this version of the code, we will ignore the 3- channel.

        NOTE: C1+/- is really (C1+/-)^2 since we are sampling C1 squared
        """
        # Extract the parameters from params
        A0, r0, C1plus, P1plus, C1minus, P1minus, r3plus, P3plus = params

        # Convert C1+/- to r1+/- and compute A1+/- and A3+ based on bound/resonance state conditions
        r1plus = self.get_r1plus(C1plus, P1plus)
        r1minus = self.get_r1minus(C1minus, P1minus)
        A1plus = self.get_A1plus(r1plus, P1plus)
        A1minus = self.get_A1minus(r1minus, P1minus)
        A3plus = self.get_A3plus(r3plus, P3plus)

        # Set the parameterization based on the order of the calculation 
        if order == 0:
            # All parameters switched off
            A0 = 0.0 # S-wave
            r0 = 0.0
            A1plus = 0.0 # P-wave
            r1plus = 0.0
            P1plus = 0.0
            A1minus = 0.0
            r1minus = 0.0
            P1minus = 0.0
            A3plus = 0.0 # F-wave
            r3plus = 0.0
            P3plus = 0.0
        elif order == 1:
            A0 = 0.0 # S-wave
            r1plus = 0.0 # P-wave
            r1minus = 0.0
            A3plus = 0.0 # F-wave
            r3plus = 0.0
            P3plus = 0.0
        elif order == 2:
            # Include all the parameters
            pass

        # Get the partial wave amplitudes
        f_c0 = self.get_fc0(A0, r0)
        f_c1 = self.get_fc1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_c3 = self.get_fc3(A3plus, r3plus, P3plus)
        f_i1 = self.get_fi1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_i3 = self.get_fi3(A3plus, r3plus, P3plus)

        # Combine the amplitudes 
        f_c = self.f_r + f_c0 + f_c1 + f_c3
        f_i = f_i1 + f_i3

        # Compute the cross section and scale to Rutheford. The factor of 10 converts to mb
        sigma = 10 * (np.abs(f_c)**2 + np.abs(f_i)**2)
        sigma_ratio = sigma / self.sigma_R
        return sigma_ratio

    

    def get_fc0(self, A0, r0):
        """
        Get the s-wave spin preserving amplitude.
        """
        cot_delta_0_minus_i = 1 / (self.data[:, 11] * self.data[:, 6]) * (-A0 + 0.5 * r0 * self.data[:, 6]**2 - 
                2 * self.data[:, 7] * (self.data[:, 9] + 1.j * self.data[:, 10]))

        return 1 / (self.data[:, 6] * cot_delta_0_minus_i)



    def get_fc1(self, A1plus, r1plus, P1plus, A1minus, r1minus, P1minus):
        """
        Get the p-wave spin preserving amplitude.
        """
        cot_delta_1_plus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1plus + 0.5 * r1plus * self.data[:, 6]**2 + 0.25 * P1plus * self.data[:, 6]**4
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))
        cot_delta_1_minus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1minus + 0.5 * r1minus * self.data[:, 6]**2 + 0.25 * P1minus * self.data[:, 6]**4 
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))

        return ((1 / self.data[:, 6]) * self.phase_1 * self.LP1 * 
                    (2 / cot_delta_1_plus_minus_i + 1 / cot_delta_1_minus_minus_i))



    def get_fc3(self, A3plus, r3plus, P3plus):
        """
        Get the f-wave spin preserving amplitude.
        """
        cot_delta_3_plus_minus_i = (1 / (self.data[:, 6]**7 * self.V3 * self.data[:, 11])) * (
            36 * (-A3plus + 0.5 * r3plus * self.data[:, 6]**2 + 0.25 * P3plus * self.data[:, 6]**4)
            - 2 * self.data[:, 7] * self.data[:, 6]**6 * self.V3 * (self.data[:, 9] + 1.j * self.data[:, 10]))

        return ((1 / self.data[:, 6]) * self.phase_3 * self.LP3 * (4 / cot_delta_3_plus_minus_i))



    def get_fi1(self, A1plus, r1plus, P1plus, A1minus, r1minus, P1minus):
        """
        Get the p-wave spin inverting amplitude.
        """
        cot_delta_1_plus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1plus + 0.5 * r1plus * self.data[:, 6]**2 + 0.25 * P1plus * self.data[:, 6]**4
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))
        cot_delta_1_minus_minus_i = ((1 / (self.data[:, 6]**3 * self.V1 * self.data[:, 11])) * 
                    (-A1minus + 0.5 * r1minus * self.data[:, 6]**2 + 0.25 * P1minus * self.data[:, 6]**4 
                    - 2 * self.data[:, 7] * self.data[:, 6]**2 * self.V1 * (self.data[:, 9] + 1.j * self.data[:, 10])))

        return ((1 / self.data[:, 6]) * self.phase_1 * np.sin(self.data[:, 1] * np.pi / 180) * self.DLP1 * 
                    (1 / cot_delta_1_minus_minus_i - 1 / cot_delta_1_plus_minus_i))



    def get_fi3(self, A3plus, r3plus, P3plus):
        """
        Get the f-wave spin inverting amplitude.
        """
        cot_delta_3_plus_minus_i = (1 / (self.data[:, 6]**7 * self.V3 * self.data[:, 11])) * (
            36 * (-A3plus + 0.5 * r3plus * self.data[:, 6]**2 + 0.25 * P3plus * self.data[:, 6]**4)
            - 2 * self.data[:, 7] * self.data[:, 6]**6 * self.V3 * (self.data[:, 9] + 1.j * self.data[:, 10]))

        return ((1 / self.data[:, 6]) * self.phase_3 * np.sin(self.data[:, 1] * np.pi / 180) * self.DLP3 * (- 1 / cot_delta_3_plus_minus_i))


    def get_ctildes(self, params):
        """
        Computes the c_tilde values from the amplitudes.
        """
        # Extract the parameters from params
        A0, r0, C1plus, P1plus, C1minus, P1minus, r3plus, P3plus = params

        # Convert C1+/- to r1+/- and compute A1+/- and A3+ based on bound/resonance state conditions
        r1plus = self.get_r1plus(C1plus, P1plus)
        r1minus = self.get_r1minus(C1minus, P1minus)
        A1plus = self.get_A1plus(r1plus, P1plus)
        A1minus = self.get_A1minus(r1minus, P1minus)

        # Get the partial wave amplitudes
        fc0_0 = self.get_fc0(0, 0)
        fc0_1 = self.get_fc0(0, r0)
        fc0_2 = self.get_fc0(A0, r0)
        fc1_0 = self.get_fc1(0, 0, 0, 0, 0, 0)
        fc1_1 = self.get_fc1(A1plus, 0, P1plus, A1minus, 0, P1minus)
        fc1_2 = self.get_fc1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)

        # The s-wave c_tildes
        c01_tilde = ((fc0_1 - fc0_0) / (fc0_0 * self.Q_numerator))[self.indices_kWminus][self.indices_for_c_bar]
        c02_tilde = ((fc0_2 - fc0_1) / (fc0_0 * np.square(self.Q_numerator)))[self.indices_kWminus][self.indices_for_c_bar]

        # The p-wave c_tildes
        c11_tilde = ((fc1_1 - fc1_0) / (fc1_0 * self.Q_numerator))[self.indices_kWminus][self.indices_for_c_bar]
        c12_tilde = ((fc1_2 - fc1_1) / (fc1_0 * np.square(self.Q_numerator)))[self.indices_kWminus][self.indices_for_c_bar]

        c1_tildes = np.concatenate([c01_tilde, c11_tilde])
        c2_tildes = np.concatenate([c02_tilde, c12_tilde])

        return c1_tildes, c2_tildes


    def set_cov_matrix(self, c_bar_squared, Lambda_B, params):
        """
        Set the covariance matrix. Sigma_jk = Delta_sigma_j (outer product) Delta_sigma_k
        """
        # Extract the parameters from params
        A0, r0, C1plus, P1plus, C1minus, P1minus, r3plus, P3plus = params

        # Convert C1+/- to r1+/- and compute A1+/- and A3+ based on bound/resonance state conditions
        r1plus = self.get_r1plus(C1plus, P1plus)
        r1minus = self.get_r1minus(C1minus, P1minus)
        A1plus = self.get_A1plus(r1plus, P1plus)
        A1minus = self.get_A1minus(r1minus, P1minus)
        A3plus = self.get_A3plus(r3plus, P3plus)

        # Get the partial wave amplitudes
        f_c0 = self.get_fc0(A0, r0)
        f_c1 = self.get_fc1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_c3 = self.get_fc3(A3plus, r3plus, P3plus)
        f_i1 = self.get_fi1(A1plus, r1plus, P1plus, A1minus, r1minus, P1minus)
        f_i3 = self.get_fi3(A3plus, r3plus, P3plus)

        # Combine the amplitudes
        f_c = self.f_r + f_c0 + f_c1 + f_c3
        f_i = f_i1 + f_i3

        # Set useful variables
        Q_tilde = self.data[:, 6]**6 / (6 * Lambda_B**4 * self.k_R**2)
        inner_prefactor = self.k_W_minus**6 / (2 * self.k_R**2 * (self.k_W_minus**4 + self.k_W_minus**2 * self.k_R**2 + self.k_R**4))
        Q_tilde_inner = (self.data[:, 6]**4 + self.data[:, 6]**2 * self.k_R**2 + self.k_R**4) / (3 * Lambda_B**4)
        above_prefactor = (self.k_W_minus**6 / self.k_W_plus**6) * (
            (self.k_W_plus**4 + self.k_W_plus**2 * self.k_R**2 + self.k_R**4) / 
            (self.k_W_minus**4 + self.k_W_minus**2 * self.k_R**2 + self.k_R**4))

        # Compute the vector of Delta_sigma_j
        Delta_sigma_lower = np.where(self.data[:, 6] <= self.k_W_minus, 2 * np.sqrt(c_bar_squared) * 
                (np.conjugate(f_c) * ((self.Q_numerator / Lambda_B)**3 * (f_c0 + f_c1) + Q_tilde * f_c3)
                + np.conjugate(f_i) * ((self.Q_numerator / Lambda_B)**3 * f_i1 + Q_tilde * f_i3)).real, np.nan)
        Delta_sigma_inner = np.where(np.logical_and(self.data[:, 6] > self.k_W_minus, self.data[:, 6] < self.k_W_plus), 2 * np.sqrt(c_bar_squared) * 
                (np.conjugate(f_c) * ((self.Q_numerator / Lambda_B)**3 * (f_c0 + f_c1) + (inner_prefactor * Q_tilde_inner) * f_c3)
                + np.conjugate(f_i) * ((self.Q_numerator / Lambda_B)**3 * f_i1 + (inner_prefactor * Q_tilde_inner) * f_i3)).real, np.nan)
        Delta_sigma_upper = np.where(self.data[:, 6] > self.k_W_plus, 2 * np.sqrt(c_bar_squared) * 
                (np.conjugate(f_c) * ((self.Q_numerator / Lambda_B)**3 * (f_c0 + f_c1) + (above_prefactor * Q_tilde) * f_c3)
                + np.conjugate(f_i) * ((self.Q_numerator / Lambda_B)**3 * f_i1 + (above_prefactor * Q_tilde) * f_i3)).real, np.nan)

        # Concatenate the piecewise vectors
        Delta_sigma = np.concatenate([arr[~np.isnan(arr)] for arr in [Delta_sigma_lower, Delta_sigma_inner, Delta_sigma_upper]])

        # Compute the covariance matrix via the outer product
        cov_theory = np.outer(Delta_sigma, Delta_sigma)

        # Combine with the experimental covariance matrix
        if self.use_theory_cov:
            self.cov_matrix = cov_theory + self.exp_piece
        else:
            self.cov_matrix = self.exp_piece

        # Compute the log determinant of the covariance matrix for the likelihood
        slog_det = np.linalg.slogdet(self.cov_matrix)
        self.Q_rest = -0.5 * (np.log(2 * np.pi) + (np.log(slog_det[0]) + slog_det[1]))













def main():
    pass

if __name__ == "__main__":
    main()