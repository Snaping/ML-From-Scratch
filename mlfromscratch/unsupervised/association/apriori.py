"""
mlfromscratch.unsupervised.association.apriori
===============================================

Apriori algorithm for frequent itemset mining and association rule generation.
"""

from __future__ import division, print_function

import itertools

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class Rule:
    """An association rule ``antecedent => consequent``.

    Parameters
    ----------
    antecedent : int or list
        The left-hand side itemset.
    consequent : int or list
        The right-hand side itemset.
    confidence : float
        Confidence of the rule.
    support : float
        Support of the full itemset (antecedent union consequent).
    """

    def __init__(self, antecedent, consequent, confidence, support):
        self.antecedent = antecedent
        self.consequent = consequent
        self.confidence = confidence
        self.support = support

    def __repr__(self):
        return (
            f"Rule({self.antecedent} => {self.consequent}, "
            f"confidence={self.confidence:.2f}, support={self.support:.3f})"
        )


class Apriori(BaseEstimator):
    """Apriori algorithm for frequent itemset mining.

    Discovers all itemsets in a transactional database whose support
    meets *min_sup*, and optionally generates association rules whose
    confidence meets *min_conf*.

    Parameters
    ----------
    min_sup : float, default=0.3
        Minimum support threshold (fraction of transactions).
    min_conf : float, default=0.81
        Minimum confidence threshold for rule generation.

    Attributes
    ----------
    freq_itemsets_ : list
        All frequent itemsets found during the last call to
        :meth:`fit` or :meth:`find_frequent_itemsets`.

    Examples
    --------
    >>> from mlfromscratch.unsupervised.association import Apriori
    >>> transactions = [[1, 2, 3], [1, 2], [1, 3], [1, 2, 3], [2, 3]]
    >>> ap = Apriori(min_sup=0.4, min_conf=0.6)
    >>> ap.fit(transactions)
    Apriori(min_conf=0.6, min_sup=0.4)
    """

    def __init__(self, min_sup=0.3, min_conf=0.81):
        self.min_sup = min_sup
        self.min_conf = min_conf

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _calculate_support(self, itemset):
        """Compute the support fraction for *itemset*.

        Parameters
        ----------
        itemset : int or list

        Returns
        -------
        support : float
        """
        count = 0
        for transaction in self._transactions:
            if self._transaction_contains_items(transaction, itemset):
                count += 1
        return count / len(self._transactions)

    @staticmethod
    def _transaction_contains_items(transaction, items):
        """Check whether *transaction* contains all *items*.

        Parameters
        ----------
        transaction : list
        items : int, str, or list

        Returns
        -------
        contains : bool
        """
        if not isinstance(items, list):
            return items in transaction
        return all(item in transaction for item in items)

    def _get_frequent_itemsets(self, candidates):
        """Filter candidates by minimum support.

        Parameters
        ----------
        candidates : list

        Returns
        -------
        frequent : list
        """
        frequent = []
        for itemset in candidates:
            support = self._calculate_support(itemset)
            if support >= self.min_sup:
                frequent.append(itemset)
        return frequent

    def _has_infrequent_itemsets(self, candidate):
        """Check if any (k-1)-subset of *candidate* is infrequent.

        Parameters
        ----------
        candidate : list

        Returns
        -------
        has_infrequent : bool
        """
        k = len(candidate)
        subsets = list(itertools.combinations(candidate, k - 1))
        for t in subsets:
            subset = list(t) if len(t) > 1 else t[0]
            if subset not in self._freq_itemsets[-1]:
                return True
        return False

    def _generate_candidates(self, freq_itemset):
        """Generate candidate itemsets of size k+1 from frequent sets of size k.

        Parameters
        ----------
        freq_itemset : list

        Returns
        -------
        candidates : list
        """
        candidates = []
        for itemset1 in freq_itemset:
            for itemset2 in freq_itemset:
                valid = False
                single_item = not isinstance(itemset1, list)
                if single_item and itemset1 < itemset2:
                    valid = True
                elif (
                    not single_item
                    and np.array_equal(itemset1[:-1], itemset2[:-1])
                    and itemset1[-1] < itemset2[-1]
                ):
                    valid = True
                if valid:
                    if single_item:
                        candidate = [itemset1, itemset2]
                    else:
                        candidate = itemset1 + [itemset2[-1]]
                    if not self._has_infrequent_itemsets(candidate):
                        candidates.append(candidate)
        return candidates

    def _rules_from_itemset(self, initial_itemset, itemset):
        """Recursively generate rules from a frequent itemset.

        Parameters
        ----------
        initial_itemset : list
            The original full itemset.
        itemset : list
            Current itemset being explored.

        Returns
        -------
        rules : list of Rule
        """
        rules = []
        k = len(itemset)
        subsets = list(itertools.combinations(itemset, k - 1))
        support = self._calculate_support(initial_itemset)

        for antecedent in subsets:
            antecedent = list(antecedent)
            antecedent_support = self._calculate_support(antecedent)
            confidence = float(f"{support / antecedent_support:.2f}")
            if confidence >= self.min_conf:
                consequent = [
                    item for item in initial_itemset if item not in antecedent
                ]
                if len(antecedent) == 1:
                    antecedent = antecedent[0]
                if len(consequent) == 1:
                    consequent = consequent[0]
                rule = Rule(
                    antecedent=antecedent,
                    consequent=consequent,
                    confidence=confidence,
                    support=support,
                )
                rules.append(rule)
                if k - 1 > 1:
                    rules += self._rules_from_itemset(initial_itemset, antecedent)
        return rules

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, transactions, y=None):
        """Discover frequent itemsets from *transactions*.

        Parameters
        ----------
        transactions : list of list
            Each element is a transaction (a list of items).
        y : ignored

        Returns
        -------
        self
        """
        self._transactions = transactions
        unique_items = set(
            item for transaction in transactions for item in transaction
        )
        self._freq_itemsets = [self._get_frequent_itemsets(unique_items)]

        while True:
            candidates = self._generate_candidates(self._freq_itemsets[-1])
            frequent = self._get_frequent_itemsets(candidates)
            if not frequent:
                break
            self._freq_itemsets.append(frequent)

        self.freq_itemsets_ = [
            itemset for sublist in self._freq_itemsets for itemset in sublist
        ]
        self._fitted = True
        return self

    def find_frequent_itemsets(self, transactions):
        """Find and return all frequent itemsets.

        Parameters
        ----------
        transactions : list of list

        Returns
        -------
        frequent_itemsets : list
        """
        self.fit(transactions)
        return self.freq_itemsets_

    def generate_rules(self, transactions):
        """Generate association rules from *transactions*.

        Parameters
        ----------
        transactions : list of list

        Returns
        -------
        rules : list of Rule
        """
        self.fit(transactions)
        frequent_itemsets = [
            itemset
            for itemset in self.freq_itemsets_
            if not isinstance(itemset, int)
        ]
        rules = []
        for itemset in frequent_itemsets:
            rules += self._rules_from_itemset(itemset, itemset)
        return rules
