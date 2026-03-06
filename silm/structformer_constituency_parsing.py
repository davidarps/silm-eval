# Add these imports near the top of the file where other imports live
from nltk import Tree

from dataclasses import dataclass
from typing import Optional, List, Any
import torch
from nltk import Tree
from silm.structformer_in_parser import *

@dataclass(kw_only=True)
class SiLMConstituencyParsingOutput(MaskedLTLMOutput):
    """
    Output type for StructFormer constituency parsing models.

    Extends MaskedLTLMOutput by additionally returning constituency trees.

    Args:
        constituency_trees (`List[nltk.Tree]`, *optional*):
            One NLTK constituency tree per batch element.
    """
    constituency_trees: Optional[List[Tree]] = None


def build_tree(depth, sen, gap=0):
  """build constituency tree from syntactic distance."""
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


class StructFormer_In_ParserModelForConstituencyParsing(StructFormer_In_ParserModel):
    """
    Extends StructFormer_In_ParserModel by attaching an NLTK constituency tree
    to the parser state and returning it from forward/parse.

    Usage:
      - Provide `tokens` (list[list[str]]) in kwargs if you want word leaves.
        Example: model(input_ids, position_ids=pos, tokens=[['I','like','it']])
      - If `tokens` is not provided, leaves will be stringified token ids.
    """

    def __init__(self, config):
        super().__init__(config)

    def _nested_to_nltk(self, nested):
        """Recursively convert nested list parse to nltk.Tree.
        Leaves are returned as strings.
        Internal nodes get label 'X'."""
        if isinstance(nested, list):
            children = [self._nested_to_nltk(child) for child in nested]
            return Tree('X', children)
        else:
            # leaf (word)
            return str(nested)

    def _build_nltk_trees_from_distance(self, distance_tensor, input_ids, tokens_arg=None, gap=0):
        """
        Build nltk.Tree objects from distance tensor for a batch.

        Args:
          distance_tensor: torch.Tensor of shape (batch, length)
          input_ids: torch.LongTensor of shape (batch, length)
          tokens_arg: optional list of lists of token strings, length=batch
          gap: optional gap forwarded to build_tree

        Returns:
          list of nltk.Tree objects, length=batch
        """
        bsz, length = distance_tensor.size()
        nltk_trees = []
        for i in range(bsz):
            seq_len = (input_ids[i] != self.config.pad).sum()
            dist_i = distance_tensor[i].clone().detach().cpu().numpy().tolist()[:seq_len]
            if tokens_arg is not None:
                # Expect tokens_arg to be list-of-lists aligned with batch
                tokens_i = tokens_arg[i]
            else:
                # fallback: use stringified token ids
                tokens_i = [str(int(t)) for t in input_ids[i].tolist()]
            tokens_i = tokens_i[:seq_len]
            # use the existing build_tree function (same as in test_self_consistency.py)
            
            parse_nested = build_tree(dist_i, tokens_i, gap=gap)
            nltk_tree = self._nested_to_nltk(parse_nested)
            nltk_trees.append(nltk_tree)
        return nltk_trees

    def parse(self, input_ids, **kwargs):
        """
        Override parse to attach 'nltk_tree' to the returned state dict.
        Accepts optional kwargs:
          - position_ids (as base)
          - tokens (list[list[str]]) to use as leaf labels
          - gap (int) passed to build_tree
        """
        # call base parse to get the usual state dict (contains 'distance', 'height', ...)
        state = super().parse(input_ids, **kwargs)

        # retrieve distance tensor and build NLTK trees
        distance = state.get('distance', None)
        if distance is not None:
            tokens_arg = kwargs.get('tokens', None)
            gap = kwargs.get('gap', 0)
            nltk_trees = self._build_nltk_trees_from_distance(distance, input_ids, tokens_arg, gap=gap)
            # attach to state
            state['nltk_tree'] = nltk_trees
        else:
            state['nltk_tree'] = None

        return state

    def forward(self, input_ids, labels=None, **kwargs):
        """
        Forward returns (MaskedLTLMOutput, state_dict) where state_dict includes
        'nltk_tree' (list of nltk.Tree per batch).
        Accepts optional kwargs:
          - position_ids
          - tokens (list[list[str]]) for leaves
          - gap for build_tree
        """
        x = input_ids
        batch_size, length = x.size()
        pos = kwargs.get('position_ids',
                         torch.arange(length, device=x.device).expand(batch_size, length))

        # Run the underlying model (same as StructFormer_In_ParserModel.forward did)
        sf_output = self.model(x, pos)
        logits, state = sf_output  # same format returned by self.model()

        # Build nltk trees from 'distance' if present
        distance = state.get('distance', None)
        if distance is not None:
            tokens_arg = kwargs.get('tokens', None)
            gap = kwargs.get('gap', 0)
            nltk_trees = self._build_nltk_trees_from_distance(distance, x, tokens_arg, gap=gap)
            state['nltk_tree'] = nltk_trees
        else:
            state['nltk_tree'] = None

        # compute loss (same as base)
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels.reshape(-1))

        # build MaskedLTLMOutput (same as base)
        return SiLMConstituencyParsingOutput(
        loss=loss,
        logits=logits.view(batch_size, length, -1),
        hidden_states=None,
        attentions=None,
        heads=state.get("head"),
        tree_att_masks=state.get("tree_att_mask"),
        rels=state.get("rels"),
        constituency_trees=nltk_trees,
    )
