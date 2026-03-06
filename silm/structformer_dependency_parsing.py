from dataclasses import dataclass
from typing import Optional, List
from silm.structformer_in_parser import MaskedLTLMOutput

import torch
import torch.nn as nn
from nltk.parse import DependencyGraph
from silm.structformer_in_parser import *
from collections import defaultdict


@dataclass(kw_only=True)
class SilmDependencyParsingOutput(MaskedLTLMOutput):
    """
    Output type for StructFormer dependency parsing.

    Args:
        dependency_heads (List[List[int]]):
            For each sentence, head index per token.
        dependency_trees (Optional[List[Any]]):
            Optional NLTK DependencyGraph objects.
    """
    dependency_heads: Optional[List[List[int]]] = None
    dependency_trees: Optional[List] = None


class StructFormerForDependencyParsing(StructFormer_In_ParserModel):

    def __init__(self, config):
        super().__init__(config)

    def _build_dependency_heads(self, head_tensor, input_ids):
        """
        Convert StructFormer head probabilities to dependency heads.

        head_tensor: (batch, length, length)
        returns: List[List[int]]
        """

        batch_size, length, _ = head_tensor.shape
        head_tensor = head_tensor.detach().cpu()

        dep_heads = []

        for b in range(batch_size):

            seq_len = (input_ids[b] != self.config.pad).sum().item()

            heads = []

            for i in range(seq_len):

                head_probs = head_tensor[b, i]

                # root if self-loop
                head_idx = torch.argmax(head_probs).item()

                heads.append(head_idx)

            dep_heads.append(heads)

        return dep_heads

    def _build_dependency_graphs(self, dep_heads, tokens):

        graphs = []

        for heads, sent in zip(dep_heads, tokens):

            dg = DependencyGraph()

            nodes = []

            for i, (word, head) in enumerate(zip(sent, heads)):

                node = {
                    "address": i + 1,
                    "word": word,
                    "lemma": None,
                    "ctag": None,
                    "tag": None,
                    "feats": None,
                    "head": head + 1 if head != i else 0,
                    "deps": defaultdict(list),
                    "rel": None,
                }

                nodes.append(node)

            for n in nodes:
                dg.add_node(n)

            graphs.append(dg)

        return graphs

    def forward(self, input_ids, labels=None, **kwargs):

        x = input_ids
        batch_size, length = x.size()

        pos = kwargs.get(
            "position_ids",
            torch.arange(length, device=x.device).expand(batch_size, length)
        )

        tokens = kwargs.get("tokens", None)

        sf_output = self.model(x, pos)

        logits, state = sf_output

        head_tensor = state["head"]

        dep_heads = self._build_dependency_heads(head_tensor, x)

        dep_graphs = None
        if tokens is not None:
            dep_graphs = self._build_dependency_graphs(dep_heads, tokens)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels.reshape(-1))

        return SilmDependencyParsingOutput(
            loss=loss,
            logits=logits.view(batch_size, length, -1),
            hidden_states=None,
            attentions=None,
            heads=head_tensor,
            tree_att_masks=state.get("tree_att_mask"),
            rels=state.get("rels"),
            dependency_heads=dep_heads,
            dependency_trees=dep_graphs
        )