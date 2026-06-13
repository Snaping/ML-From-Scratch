"""
mlfromscratch.metaheuristic.particle_swarm
==========================================

Particle Swarm Optimisation of Neural Network weights.
"""

from __future__ import division, print_function

import copy

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class ParticleSwarmOptimizedNN(BaseEstimator):
    """Particle Swarm Optimisation applied to neural network weights.

    Each particle in the swarm represents a neural network whose layer
    weights are updated according to PSO velocity rules (inertia,
    cognitive, and social components).

    Parameters
    ----------
    population_size : int, default=20
        Number of particles (neural networks) in the swarm.
    model_builder : callable or None
        A factory function ``model_builder(n_inputs, n_outputs)`` that
        returns a ``NeuralNetwork`` instance.
    inertia_weight : float, default=0.8
        Inertia coefficient for velocity update.
    cognitive_weight : float, default=2.0
        Cognitive (personal-best) coefficient.
    social_weight : float, default=2.0
        Social (global-best) coefficient.
    max_velocity : float, default=20
        Maximum absolute velocity.

    Attributes
    ----------
    best_individual_ : object
        The globally best particle found during evolution.

    Notes
    -----
    Depends on ``mlfromscratch.deep_learning`` sub-package.  Intended
    as a pedagogical reference.

    Examples
    --------
    >>> # pso = ParticleSwarmOptimizedNN(population_size=10, model_builder=build_fn)
    >>> # best = pso.evolve(X, y, n_generations=50)
    """

    def __init__(
        self,
        population_size=20,
        model_builder=None,
        inertia_weight=0.8,
        cognitive_weight=2.0,
        social_weight=2.0,
        max_velocity=20,
    ):
        self.population_size = population_size
        self.model_builder = model_builder
        self.inertia_weight = inertia_weight
        self.cognitive_weight = cognitive_weight
        self.social_weight = social_weight
        self.max_velocity = max_velocity

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_model(self, model_id):
        """Create a new particle (neural network).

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
        model.highest_fitness = 0
        model.accuracy = 0
        model.best_layers = copy.copy(model.layers)
        model.velocity = []
        for layer in model.layers:
            velocity = {"W": 0, "w0": 0}
            if hasattr(layer, "W"):
                velocity = {
                    "W": np.zeros_like(layer.W),
                    "w0": np.zeros_like(layer.w0),
                }
            model.velocity.append(velocity)
        return model

    def _initialize_population(self):
        """Create the initial swarm."""
        self._population = []
        for i in range(self.population_size):
            model = self._build_model(model_id=i)
            self._population.append(model)

    def _update_weights(self, individual):
        """Update the particle's weights using PSO velocity rules.

        Parameters
        ----------
        individual : NeuralNetwork
        """
        r1 = np.random.uniform()
        r2 = np.random.uniform()
        min_v = -self.max_velocity
        max_v = self.max_velocity

        for i, layer in enumerate(individual.layers):
            if hasattr(layer, "W"):
                # Weight velocity
                v_W = (
                    self.inertia_weight * individual.velocity[i]["W"]
                    + self.cognitive_weight
                    * r1
                    * (individual.best_layers[i].W - layer.W)
                    + self.social_weight
                    * r2
                    * (self.best_individual_.layers[i].W - layer.W)
                )
                individual.velocity[i]["W"] = np.clip(v_W, min_v, max_v)

                # Bias velocity
                v_w0 = (
                    self.inertia_weight * individual.velocity[i]["w0"]
                    + self.cognitive_weight
                    * r1
                    * (individual.best_layers[i].w0 - layer.w0)
                    + self.social_weight
                    * r2
                    * (self.best_individual_.layers[i].w0 - layer.w0)
                )
                individual.velocity[i]["w0"] = np.clip(v_w0, min_v, max_v)

                # Apply velocity
                individual.layers[i].W += individual.velocity[i]["W"]
                individual.layers[i].w0 += individual.velocity[i]["w0"]

    def _calculate_fitness(self, individual):
        """Evaluate a single particle.

        Parameters
        ----------
        individual : NeuralNetwork
        """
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
        """Run PSO for *n_generations*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.
        y : np.ndarray of shape (n_samples, n_outputs)
            One-hot encoded targets.
        n_generations : int, default=50
            Number of PSO iterations.
        verbose : bool, default=False
            Print progress each generation.

        Returns
        -------
        best_individual : NeuralNetwork
            The globally best particle.
        """
        self._X, self._y = X, y
        self._initialize_population()

        self.best_individual_ = copy.copy(self._population[0])

        for epoch in range(n_generations):
            for individual in self._population:
                self._update_weights(individual)
                self._calculate_fitness(individual)

                if individual.fitness > individual.highest_fitness:
                    individual.best_layers = copy.copy(individual.layers)
                    individual.highest_fitness = individual.fitness

                if individual.fitness > self.best_individual_.fitness:
                    self.best_individual_ = copy.copy(individual)

            if verbose:
                print(
                    f"[{epoch} Best Individual - "
                    f"ID: {self.best_individual_.id} "
                    f"Fitness: {self.best_individual_.fitness:.5f}, "
                    f"Accuracy: {100.0 * self.best_individual_.accuracy:.1f}%]"
                )

        self._fitted = True
        return self.best_individual_
