"""
mlfromscratch.supervised.regression
======================================

Linear regression models: ordinary, ridge, lasso, elastic net,
polynomial and Bayesian.
"""

from mlfromscratch.supervised.regression.linear import LinearRegression
from mlfromscratch.supervised.regression.ridge import RidgeRegression
from mlfromscratch.supervised.regression.lasso import LassoRegression
from mlfromscratch.supervised.regression.elastic_net import ElasticNet
from mlfromscratch.supervised.regression.polynomial import (
    PolynomialRegression,
    PolynomialRidgeRegression,
)
from mlfromscratch.supervised.regression.bayesian import BayesianRegression

__all__ = [
    "LinearRegression",
    "RidgeRegression",
    "LassoRegression",
    "ElasticNet",
    "PolynomialRegression",
    "PolynomialRidgeRegression",
    "BayesianRegression",
]
