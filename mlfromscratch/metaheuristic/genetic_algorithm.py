"""
mlfromscratch.metaheuristic.genetic_algorithm
=============================================

Simple genetic algorithm for string optimisation.
"""

from __future__ import division, print_function

import string

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class GeneticAlgorithm(BaseEstimator):
    """Genetic Algorithm for string matching.

    Evolves a population of random strings toward a user-specified
    target using selection, crossover, and mutation operators.

    Parameters
    ----------
    target_string : str
        The target string the algorithm should try to produce.
    population_size : int, default=100
        Number of individuals in each generation.
    mutation_rate : float, default=0.05
        Probability that any character in an individual will be
        randomly replaced.

    Attributes
    ----------
    best_individual_ : str
        The best individual found at the end of evolution.
    best_fitness_ : float
        Fitness of the best individual.

    Examples
    --------
    >>> from mlfromscratch.metaheuristic import GeneticAlgorithm
    >>> ga = GeneticAlgorithm(target_string="Hello", population_size=50, mutation_rate=0.05)
    >>> ga.run(iterations=100)  # doctest: +SKIP
    """

    def __init__(self, target_string="", population_size=100, mutation_rate=0.05):
        self.target_string = target_string
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self._letters = [" "] + list(string.ascii_letters)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _initialize(self):
        """Create initial random population."""
        self._population = []
        for _ in range(self.population_size):
            individual = "".join(
                np.random.choice(self._letters, size=len(self.target_string))
            )
            self._population.append(individual)

    def _calculate_fitness(self):
        """Compute fitness for each individual.

        Returns
        -------
        population_fitness : list of float
        """
        population_fitness = []
        for individual in self._population:
            loss = 0
            for i in range(len(individual)):
                letter_i1 = self._letters.index(individual[i])
                letter_i2 = self._letters.index(self.target_string[i])
                loss += abs(letter_i1 - letter_i2)
            fitness = 1.0 / (loss + 1e-6)
            population_fitness.append(fitness)
        return population_fitness

    def _mutate(self, individual):
        """Apply random character mutations.

        Parameters
        ----------
        individual : str

        Returns
        -------
        mutated : str
        """
        chars = list(individual)
        for j in range(len(chars)):
            if np.random.random() < self.mutation_rate:
                chars[j] = np.random.choice(self._letters)
        return "".join(chars)

    def _crossover(self, parent1, parent2):
        """Single-point crossover.

        Parameters
        ----------
        parent1, parent2 : str

        Returns
        -------
        child1, child2 : str
        """
        cross_i = np.random.randint(0, len(parent1))
        child1 = parent1[:cross_i] + parent2[cross_i:]
        child2 = parent2[:cross_i] + parent1[cross_i:]
        return child1, child2

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X=None, y=None):
        """No-op (GA does not follow the standard fit paradigm).

        Returns
        -------
        self
        """
        self._fitted = True
        return self

    def run(self, iterations=500, verbose=False):
        """Run the genetic algorithm.

        Parameters
        ----------
        iterations : int, default=500
            Maximum number of generations.
        verbose : bool, default=False
            Print progress each generation.

        Returns
        -------
        self
        """
        self._initialize()

        best_individual = ""
        best_fitness = 0.0

        for epoch in range(iterations):
            population_fitness = self._calculate_fitness()
            fittest_idx = np.argmax(population_fitness)
            best_individual = self._population[fittest_idx]
            best_fitness = population_fitness[fittest_idx]

            if best_individual == self.target_string:
                break

            # Selection probabilities proportional to fitness
            total = sum(population_fitness)
            parent_probs = [f / total for f in population_fitness]

            new_population = []
            for _ in np.arange(0, self.population_size, 2):
                p1, p2 = np.random.choice(
                    self._population, size=2, p=parent_probs, replace=False
                )
                c1, c2 = self._crossover(p1, p2)
                new_population += [self._mutate(c1), self._mutate(c2)]

            if verbose:
                print(
                    f"[{epoch} Closest Candidate: '{best_individual}', "
                    f"Fitness: {best_fitness:.2f}]"
                )
            self._population = new_population

        self.best_individual_ = best_individual
        self.best_fitness_ = best_fitness
        self._fitted = True
        return self
