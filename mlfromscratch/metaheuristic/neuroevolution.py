"""
mlfromscratch.metaheuristic.neuroevolution
==========================================

Evolutionary optimisation of neural network weights.
"""

from __future__ import division, print_function

import copy

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class Neuroevolution(BaseEstimator):
    """Evolutionary optimisation of Neural Networks.

    Maintains a population of neural networks and evolves them using
    tournament selection, crossover, and Gaussian mutation.

    Parameters
    ----------
    population_size : int, default=20
        Number of individuals in the population.
    mutation_rate : float, default=0.01
        Probability that any individual weight will be mutated.
    model_builder : callable or None
        A factory function ``model_builder(n_inputs, n_outputs)`` that
        returns a ``NeuralNetwork`` instance.  Must be set before
        calling :meth:`evolve`.

    Attributes
    ----------
    best_individual_ : object
        The fittest individual found at the end of evolution.

    Notes
    -----
    Depends on ``mlfromscratch.deep_learning`` sub-package.  Intended
    as a pedagogical reference.

    Examples
    --------
    >>> # ne = Neuroevolution(population_size=20, mutation_rate=0.01, model_builder=build_fn)
    >>> # best = ne.evolve(X, y, n_generations=50)
    """

    def __init__(self, population_size=20, mutation_rate=0.01, model_builder=None):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.model_builder = model_builder

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_model(self, model_id):
        """Create a new individual.

        Parameters
        ----------
        model_id : int

        Returns
        -------
        model : NeuralNetwork
        """
        model = self.model_builder(
            n_inputs=self._X.shape[1], n_outputs=self._y.shape[1]
        )
        model.id = model_id
        model.fitness = 0
        model.accuracy = 0
        return model

    def _initialize_population(self):
        """Create the initial population."""
        self._population = []
        for _ in range(self.population_size):
            model = self._build_model(model_id=np.random.randint(1000))
            self._population.append(model)

    def _mutate(self, individual, var=1.0):
        """Add Gaussian noise to weights with probability *mutation_rate*.

        Parameters
        ----------
        individual : NeuralNetwork
        var : float

        Returns
        -------
        individual : NeuralNetwork
        """
        for layer in individual.layers:
            if hasattr(layer, "W"):
                mask = np.random.binomial(
                    1, p=self.mutation_rate, size=layer.W.shape
                )
                layer.W += (
                    np.random.normal(loc=0, scale=var, size=layer.W.shape) * mask
                )
                mask = np.random.binomial(
                    1, p=self.mutation_rate, size=layer.w0.shape
                )
                layer.w0 += (
                    np.random.normal(loc=0, scale=var, size=layer.w0.shape) * mask
                )
        return individual

    def _inherit_weights(self, child, parent):
        """Copy weights from *parent* to *child*.

        Parameters
        ----------
        child, parent : NeuralNetwork
        """
        for i in range(len(child.layers)):
            if hasattr(child.layers[i], "W"):
                child.layers[i].W = parent.layers[i].W.copy()
                child.layers[i].w0 = parent.layers[i].w0.copy()

    def _crossover(self, parent1, parent2):
        """Neuron-level crossover between two parents.

        Parameters
        ----------
        parent1, parent2 : NeuralNetwork

        Returns
        -------
        child1, child2 : NeuralNetwork
        """
        child1 = self._build_model(model_id=parent1.id + 1)
        self._inherit_weights(child1, parent1)
        child2 = self._build_model(model_id=parent2.id + 1)
        self._inherit_weights(child2, parent2)

        for i in range(len(child1.layers)):
            if hasattr(child1.layers[i], "W"):
                n_neurons = child1.layers[i].W.shape[1]
                cutoff = np.random.randint(0, n_neurons)
                child1.layers[i].W[:, cutoff:] = parent2.layers[i].W[
                    :, cutoff:
                ].copy()
                child1.layers[i].w0[:, cutoff:] = parent2.layers[i].w0[
                    :, cutoff:
                ].copy()
                child2.layers[i].W[:, cutoff:] = parent1.layers[i].W[
                    :, cutoff:
                ].copy()
                child2.layers[i].w0[:, cutoff:] = parent1.layers[i].w0[
                    :, cutoff:
                ].copy()

        return child1, child2

    def _calculate_fitness(self):
        """Evaluate all individuals on the dataset."""
        for individual in self._population:
            loss, acc = individual.test_on_batch(self._X, self._y)
            individual.fitness = 1.0 / (loss + 1e-8)
            individual.accuracy = acc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """No-op; use :meth:`evolve` instead.

        Parameters
        ----------
        X : np.ndarray
        y : np.ndarray or None

        Returns
        -------
        self
        """
        self._fitted = True
        return self

    def evolve(self, X, y, n_generations=50, verbose=False):
        """Evolve the population for *n_generations*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.
        y : np.ndarray of shape (n_samples, n_outputs)
            One-hot encoded targets.
        n_generations : int, default=50
            Number of generations to evolve.
        verbose : bool, default=False
            Print progress each generation.

        Returns
        -------
        best_individual : NeuralNetwork
            The fittest individual found.
        """
        self._X, self._y = X, y
        self._initialize_population()

        n_winners = int(self.population_size * 0.4)
        n_parents = self.population_size - n_winners

        fittest_individual = None

        for epoch in range(n_generations):
            self._calculate_fitness()

            sorted_i = np.argsort(
                [m.fitness for m in self._population]
            )[::-1]
            self._population = [self._population[i] for i in sorted_i]

            fittest_individual = self._population[0]

            if verbose:
                print(
                    f"[{epoch} Best Individual - "
                    f"Fitness: {fittest_individual.fitness:.5f}, "
                    f"Accuracy: {100.0 * fittest_individual.accuracy:.1f}%]"
                )

            next_population = [self._population[i] for i in range(n_winners)]

            total_fitness = np.sum(
                [m.fitness for m in self._population]
            )
            parent_probs = [m.fitness / total_fitness for m in self._population]
            parents = np.random.choice(
                self._population,
                size=n_parents,
                p=parent_probs,
                replace=False,
            )
            for i in range(0, len(parents), 2):
                c1, c2 = self._crossover(parents[i], parents[i + 1])
                next_population += [self._mutate(c1), self._mutate(c2)]

            self._population = next_population

        self.best_individual_ = fittest_individual
        self._fitted = True
        return fittest_individual
