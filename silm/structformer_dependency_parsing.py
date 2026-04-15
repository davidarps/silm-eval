from dataclasses import dataclass
from typing import Optional, List

import torch
import torch.nn as nn
from nltk.parse import DependencyGraph

from silm.structformer_in_parser import *


@dataclass(kw_only=True)
class SilmDependencyParsingOutput(MaskedLTLMOutput):
    """
    Output type for StructFormer dependency parsing.

    Args:
        dependency_heads:
            For each sentence, a list of head indices (0-based, with -1 for root).
        dependency_trees:
            NLTK DependencyGraph objects, one per sentence.
    """
    dependency_heads: Optional[List[List[int]]] = None
    dependency_trees: Optional[List[DependencyGraph]] = None


def build_tree(depth, sen, gap=0):
    """Build constituency tree from syntactic distance."""
    assert len(depth) >= 0
    assert len(depth) == len(sen)

    if len(depth) == 1:
        parse_tree = sen[0]
    else:
        max_depth = max(depth[:-1])
        assert depth[-1] > max_depth
        parse_tree = []
        sub_sen = []
        sub_depth = []
        for d, w in zip(depth, sen):
            sub_sen.append(w)
            sub_depth.append(d)
            if d >= max_depth - gap:
                parse_tree.append(build_tree(sub_depth, sub_sen, gap))
                sub_sen = []
                sub_depth = []
    return parse_tree


class StructFormerForDependencyParsing(StructFormer_In_ParserModel):
    """
    Extends StructFormer_In_ParserModel by converting the distance-based binary
    constituency tree into a dependency tree using the recursive algorithm
    described in the paper.

    The output contains:
      - dependency_heads: list of head indices per token (0-based, root = -1)
      - dependency_trees: list of nltk.parse.DependencyGraph objects
    """

    def __init__(self, config):
        super().__init__(config)

    def _tree_to_dependencies(self, tree, delta):
        """
        Algorithm 2: conversion from binary constituency tree to dependency edges.

        Returns
        -------
        edges : list[tuple[int, int]]
            List of (head, dependent) edges, 0-based token indices.
        parent : int
            The head token of the current subtree.
        """
        # leaf
        if not isinstance(tree, list):
            return [], tree

        # Algorithm 2 assumes binary trees, but build_tree can occasionally yield
        # nodes with >2 children if distances tie. We fold left-to-right.
        edges, parent = self._tree_to_dependencies(tree[0], delta)

        for child in tree[1:]:
            child_edges, child_parent = self._tree_to_dependencies(child, delta)
            edges.extend(child_edges)

            if delta[parent] > delta[child_parent]:
                # parent is the head
                edges.append((parent, child_parent))
            else:
                # child_parent becomes the new head
                edges.append((child_parent, parent))
                parent = child_parent

        return edges, parent

    def _heads_to_dependency_graph(self, words, heads):
        """
        Build an nltk DependencyGraph from 1-based heads ( for root).
        Also increments heads list (assumes that the head list was previously
        indexed by 0, with -1 for root)
        """
        lines = []
        for i, (word, head) in enumerate(zip(words, heads), start=1):
            #head_conll = 0 if head == -1 else head + 1
            rel = "root" if head == 0 else "dep"
            lines.append(
                f"{i}\t{word}\t_\t_\t_\t_\t{head}\t{rel}\t_\t_"
            )
        return DependencyGraph("\n".join(lines))

    def _build_dependency_outputs(self, state, input_ids, tokens_arg=None, gap=0):
        """
        Build dependency heads + DependencyGraph objects from distance scores.
        """

        distance_tensor = state["distance"]
        delta_tensor = state["height"] # height
        bsz, _ = distance_tensor.size()
        dep_heads = []
        dep_trees = []

        for i in range(bsz):
            seq_len = (input_ids[i] != self.config.pad).sum().item()

            distance = distance_tensor[i].detach().cpu().tolist()[:seq_len]
            delta = delta_tensor[i].detach().cpu().tolist()[:seq_len]

            # Build the constituency tree from syntactic distances
            binary_tree = build_tree(distance, list(range(seq_len)), gap=gap)

            # Convert constituency tree to dependency edges
            edges, root = self._tree_to_dependencies(binary_tree, delta)

            heads = [0] * seq_len
            for parent, child in edges:
                heads[child] = parent+1
            heads[root] = 0  # root of the dependency tree

            dep_heads.append(heads)

            if tokens_arg is not None:
                words = tokens_arg[i][:seq_len]
            else:
                words = [str(int(t)) for t in input_ids[i].tolist()[:seq_len]]

            dep_trees.append(self._heads_to_dependency_graph(words, heads))

        return dep_heads, dep_trees

    def parse(self, input_ids, **kwargs):
        """
        Return the normal StructFormer parser state plus dependency outputs.
        """
        state = super().parse(input_ids, **kwargs)

        distance = state.get("distance", None)
        if distance is not None:
            tokens_arg = kwargs.get("tokens", None)
            gap = kwargs.get("gap", 0)

            dep_heads, dep_trees = self._build_dependency_outputs(
                state, input_ids, tokens_arg=tokens_arg, gap=gap
            )
            state["dependency_heads"] = dep_heads
            state["dependency_trees"] = dep_trees
        else:
            state["dependency_heads"] = None
            state["dependency_trees"] = None

        return state

    def forward(self, input_ids, labels=None, **kwargs):
        """
        Forward returns SilmDependencyParsingOutput.
        """
        x = input_ids
        batch_size, length = x.size()
        pos = kwargs.get(
            "position_ids",
            torch.arange(length, device=x.device).expand(batch_size, length),
        )

        tokens_arg = kwargs.get("tokens", None)
        gap = kwargs.get("gap", 0)

        sf_output = self.model(x, pos)
        logits, state = sf_output

        dep_heads, dep_trees = self._build_dependency_outputs(
            state, x, tokens_arg=tokens_arg, gap=gap
        )

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels.reshape(-1))

        return SilmDependencyParsingOutput(
            loss=loss,
            logits=logits.view(batch_size, length, -1),
            hidden_states=None,
            attentions=None,
            heads=state.get("head"),
            tree_att_masks=state.get("tree_att_mask"),
            rels=state.get("rels"),
            dependency_heads=dep_heads,
            dependency_trees=dep_trees,
        )