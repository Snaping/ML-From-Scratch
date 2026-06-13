"""
mlfromscratch.unsupervised.association.fp_growth
=================================================

FP-Growth algorithm for frequent itemset mining.
"""

from __future__ import division, print_function

from mlfromscratch.base.estimator import BaseEstimator


class FPTreeNode:
    """A node in the FP-tree.

    Parameters
    ----------
    item : str or None
        The item stored at this node.
    support : int, default=1
        The count (support) of the item along this path.
    """

    def __init__(self, item=None, support=1):
        self.item = item
        self.support = support
        self.children = {}


class FPGrowth(BaseEstimator):
    """FP-Growth algorithm for frequent itemset mining.

    Builds an FP-tree from the transaction database and mines it
    recursively to discover all itemsets whose support meets
    *min_sup*.  Generally faster than Apriori for large databases
    because it requires only two passes over the data.

    Parameters
    ----------
    min_sup : float or int, default=0.3
        Minimum support threshold.  If a float in (0, 1) it is
        interpreted as a *fraction* of the total number of
        transactions; if an int >= 1, as an absolute count.

    Attributes
    ----------
    frequent_itemsets_ : list of list
        All frequent itemsets found during the last call to
        :meth:`fit` or :meth:`find_frequent_itemsets`.

    Examples
    --------
    >>> from mlfromscratch.unsupervised.association import FPGrowth
    >>> transactions = [
    ...     ["a", "b", "c"], ["a", "b"], ["a", "c"],
    ...     ["a", "b", "c"], ["b", "c"],
    ... ]
    >>> fp = FPGrowth(min_sup=2)
    >>> fp.fit(transactions)
    FPGrowth(min_sup=2)
    """

    def __init__(self, min_sup=0.3):
        self.min_sup = min_sup

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_min_sup(self, n_transactions):
        """Return the absolute minimum support count.

        Parameters
        ----------
        n_transactions : int

        Returns
        -------
        min_sup_count : int
        """
        if isinstance(self.min_sup, float) and self.min_sup < 1.0:
            return max(1, int(self.min_sup * n_transactions))
        return int(self.min_sup)

    def _calculate_support(self, item, transactions):
        """Count transactions containing *item*.

        Parameters
        ----------
        item : str
        transactions : list of list

        Returns
        -------
        count : int
        """
        return sum(1 for t in transactions if item in t)

    def _get_frequent_items(self, transactions):
        """Return frequent single items sorted by support (descending).

        Parameters
        ----------
        transactions : list of list

        Returns
        -------
        frequent_items : list of [item]
        """
        min_sup_count = self._resolve_min_sup(len(transactions))
        unique_items = set(
            item for transaction in transactions for item in transaction
        )
        items = []
        for item in unique_items:
            sup = self._calculate_support(item, transactions)
            if sup >= min_sup_count:
                items.append([item, sup])
        items.sort(key=lambda x: x[1], reverse=True)
        return [[el[0]] for el in items]

    def _insert_tree(self, node, children):
        """Insert a transaction path into the FP-tree.

        Parameters
        ----------
        node : FPTreeNode
        children : list
        """
        if not children:
            return
        child_item = children[0]
        if child_item in node.children:
            node.children[child_item].support += 1
        else:
            node.children[child_item] = FPTreeNode(item=child_item)
        self._insert_tree(node.children[child_item], children[1:])

    def _construct_tree(self, transactions, frequent_items=None):
        """Build the FP-tree from *transactions*.

        Parameters
        ----------
        transactions : list of list
        frequent_items : list of [item], optional

        Returns
        -------
        root : FPTreeNode
        """
        if not frequent_items:
            frequent_items = self._get_frequent_items(transactions)
        unique_frequent = list(
            set(item for itemset in frequent_items for item in itemset)
        )
        root = FPTreeNode()
        for transaction in transactions:
            transaction = [
                item for item in transaction if item in unique_frequent
            ]
            transaction.sort(key=lambda item: frequent_items.index([item]))
            self._insert_tree(root, transaction)
        return root

    def print_tree(self, node=None, indent_times=0):
        """Print the FP-tree (for debugging).

        Parameters
        ----------
        node : FPTreeNode, optional
        indent_times : int
        """
        if not node:
            node = self.tree_root_
        indent = "    " * indent_times
        print(f"{indent}{node.item}:{node.support}")
        for child_key in node.children:
            self.print_tree(node.children[child_key], indent_times + 1)

    def _is_prefix(self, itemset, node):
        """Check if *itemset* is a prefix path from *node*.

        Parameters
        ----------
        itemset : list
        node : FPTreeNode

        Returns
        -------
        is_prefix : bool
        """
        for item in itemset:
            if item not in node.children:
                return False
            node = node.children[item]
        return True

    def _get_itemset_key(self, itemset):
        """Create a hash key for an itemset.

        Parameters
        ----------
        itemset : list

        Returns
        -------
        key : str
        """
        if len(itemset) > 1:
            return "-".join(itemset)
        return str(itemset[0])

    def _determine_prefixes(self, itemset, node, prefixes=None):
        """Collect prefix paths for *itemset* from the FP-tree.

        Parameters
        ----------
        itemset : list
        node : FPTreeNode
        prefixes : list, optional
        """
        if not prefixes:
            prefixes = []
        if self._is_prefix(itemset, node):
            key = self._get_itemset_key(itemset)
            if key not in self._prefixes:
                self._prefixes[key] = []
            self._prefixes[key].append(
                {
                    "prefix": prefixes,
                    "support": node.children[itemset[0]].support,
                }
            )
        for child_key in node.children:
            child = node.children[child_key]
            self._determine_prefixes(
                itemset, child, prefixes + [child.item]
            )

    def _determine_frequent_itemsets(self, conditional_database, suffix):
        """Recursively mine frequent itemsets from the conditional database.

        Parameters
        ----------
        conditional_database : list of list
        suffix : list or None
        """
        frequent_items = self._get_frequent_items(conditional_database)
        cond_tree = None

        if suffix:
            cond_tree = self._construct_tree(conditional_database, frequent_items)
            self.frequent_itemsets_ += [
                el + suffix for el in frequent_items
            ]

        self._prefixes = {}
        for itemset in frequent_items:
            if not cond_tree:
                cond_tree = self.tree_root_
            self._determine_prefixes(itemset, cond_tree)
            cond_db = []
            key = self._get_itemset_key(itemset)
            if key in self._prefixes:
                for el in self._prefixes[key]:
                    for _ in range(el["support"]):
                        cond_db.append(el["prefix"])
                new_suffix = itemset + suffix if suffix else itemset
                self._determine_frequent_itemsets(cond_db, suffix=new_suffix)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, transactions, y=None):
        """Build the FP-tree and mine frequent itemsets.

        Parameters
        ----------
        transactions : list of list
            Each element is a transaction containing items.
        y : ignored

        Returns
        -------
        self
        """
        self.frequent_itemsets_ = []
        self._prefixes = {}
        self.tree_root_ = self._construct_tree(transactions)
        self._determine_frequent_itemsets(transactions, suffix=None)
        self._fitted = True
        return self

    def find_frequent_itemsets(self, transactions, show_tree=False):
        """Build FP-tree and return all frequent itemsets.

        Parameters
        ----------
        transactions : list of list
        show_tree : bool, default=False
            If ``True``, print the FP-tree to stdout.

        Returns
        -------
        frequent_itemsets : list of list
        """
        self.fit(transactions)
        if show_tree:
            print("FP-Growth Tree:")
            self.print_tree(self.tree_root_)
        return self.frequent_itemsets_
