#!/usr/bin/env/python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 11:12:43 EDT 2025

@author: Andrius Burnelis
"""
import sys; sys.path.append('./')
import numpy as np
import c_models_f_wave_unc as f_models


def initialize(parameterization, data, gauss_prior_f, use_theory_cov, param_bounds = None, params_prior = None):
    # Setup the model
    if parameterization == 'sim_F_wave_theory_unc':
        if param_bounds is None:
            param_bounds = np.array([[-0.02, 0.06], [-3, 3], [5.0, 25.0], [-6, 6], 
                                        [5.0, 25.0], [-6, 6], [-3, 2], [-5, 5]]) # lower, upper
        if params_prior is None:
            params_prior = np.array([[0.025, 0.015], [0.8, 0.4], [13.84, 1.63], [0.0, 1.6], 
                                        [12.59, 1.85], [0.0, 1.6], [0, 1], [0, 1]]) # center, width
        gauss_prior_params = np.hstack([param_bounds, params_prior])
        labels = ['$\\bar{c}^{2}$', '$\\Lambda_{B}$', '$A_{0}$', '$r_{0}$', '$(C_{1}^{+})^{2}$', '$P_{1}^{+}$', '$(C_{1}^{-})^{2}$', '$P_{1}^{-}$', '$r_{3}^{+}$', '$P_{3}^{+}$']
        model = f_models.F_Wave_Fitted_A3r3minus(data, gauss_prior_params, gauss_prior_f, use_theory_cov)
    elif parameterization == 'sim_F_no_5_2_minus':
        if param_bounds is None:
            param_bounds = np.array([[-0.02, 0.06], [-3, 3], [5.0, 25.0], [-6, 6], 
                                        [5.0, 25.0], [-6, 6], [-3, 2], [-5, 5]]) # lower, upper
        if params_prior is None:
            params_prior = np.array([[0.025, 0.015], [0.8, 0.4], [13.84, 1.63], [0.0, 1.6], 
                                        [12.59, 1.85], [0.0, 1.6], [0, 1], [0, 1]]) # center, width
        gauss_prior_params = np.hstack([param_bounds, params_prior])
        labels = ['$\\bar{c}^{2}$', '$\\Lambda_{B}$', '$A_{0}$', '$r_{0}$', '$(C_{1}^{+})^{2}$', '$P_{1}^{+}$', '$(C_{1}^{-})^{2}$', '$P_{1}^{-}$', '$r_{3}^{+}$', '$P_{3}^{+}$']
        model = f_models.F_Wave_no_5_2_minus(data, gauss_prior_params, gauss_prior_f, use_theory_cov)
    else:
        sys.stderr.write('Parameterization error: {} is not a valid parameterization'.format(parameterization))
        sys.exit(-1)

    # Add normalization labels
    if labels is not None:
        for i in range(0, int(np.max(model.norm_dim) + 1)):
            labels.append('$f_{}$'.format(i))

    return labels, model

def main():
    print("\n****** Should crash and say that NoneType is not subscriptable....\n")
    initialize('sim_F_wave_theory_unc', None, None, False)
    sys.exit(0)

if __name__ == "__main__":
    main()