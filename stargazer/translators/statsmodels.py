"""
Compatibility layer with results from statsmodels.
"""

from math import sqrt

from statsmodels.base.wrapper import ResultsWrapper
from statsmodels.regression.linear_model import RegressionResults
import pandas as pd

from ..starlib import _extract_feature
from . import register_class

# For features that are simple attributes of "model", establish the
# mapping with internal name:

statsmodels_map = {'p_values' : 'pvalues',
                   'cov_values' : 'params',
                   'cov_std_err' : 'bse',
                   'r2' : 'rsquared',
                   'r2_adj' : 'rsquared_adj',
                   'pseudo_r2' : 'prsquared',
                   'f_p_value' : 'f_pvalue',
                   'degree_freedom' : 'df_model',
                   'degree_freedom_resid' : 'df_resid',
                   'nobs' : 'nobs',
                   'f_statistic' : 'fvalue'
                   }

def extract_model_data(model):

    data = {}
    for key, val in statsmodels_map.items():
        data[key] = _extract_feature(model, val)

    data['dependent_variable'] = model.model.endog_names

    params = data['cov_values']
    if isinstance(params, pd.Series):
        data['cov_names'] = params.index.values
    else:
        data['cov_names'] = model.model.exog_names

    # Unwrapped results (such as get_robustcov_results()) and NumPy-based
    # models return positional arrays. Use the fitted model's term names.
    for what in 'cov_values', 'p_values', 'cov_std_err':
        if not isinstance(data[what], pd.Series):
            data[what] = pd.Series(data[what], index=data['cov_names'])

    intervals = model.conf_int()
    if not isinstance(intervals, pd.DataFrame):
        intervals = pd.DataFrame(intervals, index=data['cov_names'])
    data['conf_int_low_values'] = intervals.iloc[:, 0]
    data['conf_int_high_values'] = intervals.iloc[:, 1]
    data['resid_std_err'] = (sqrt(sum(model.resid**2) / model.df_resid)
                             if hasattr(model, 'resid') else None)

    # Workaround for
    # https://github.com/statsmodels/statsmodels/issues/6778:
    if 'f_statistic' in data:
        data['f_statistic'] = (lambda x : x[0, 0] if getattr(x, 'ndim', 0)
                               else x)(data['f_statistic'])

    return data


classes = [(ResultsWrapper, extract_model_data),
           (RegressionResults, extract_model_data),
           ]

for klass, translator in classes:
    register_class(klass, translator)

