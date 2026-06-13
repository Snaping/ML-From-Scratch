"""DEPRECATED: Use mlfromscratch.supervised.regression instead."""
from mlfromscratch.supervised.regression import *  # noqa: F401,F403
from mlfromscratch.supervised.regression import (  # noqa: F401
    LinearRegression,
    LassoRegression,
    PolynomialRegression,
    RidgeRegression,
    PolynomialRidgeRegression,
    ElasticNet,
)
from mlfromscratch.supervised.regression.bayesian import BayesianRegression  # noqa: F401
from mlfromscratch.supervised.regression._base import (  # noqa: F401
    RegressionModel as Regression,
    L1Regularization as l1_regularization,
    L2Regularization as l2_regularization,
    L1L2Regularization as l1_l2_regularization,
)
