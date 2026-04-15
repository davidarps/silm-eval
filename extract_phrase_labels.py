import argparse
import spacy, benepar
from tqdm import tqdm
from transformers import AutoTokenizer
import json

from typing import List, Tuple, Dict, Any, Optional
from nltk import Tree
from collections import defaultdict
import numpy as np

# --- helpers -----------------------------------------------------------------

PTB_MAP = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "``": '"',
    "''": '"',
    "–": "-",  # common variants
}

def normalize_ptb(tok: str) -> str:
    tok = PTB_MAP.get(tok, tok)
    # remove weird invisible markers that sometimes show up in tokens
    tok = tok.replace("\u0120", " ")
    return tok

def _join_tokens_text(tokens):
    return " ".join([t.text for t in tokens])

# --- leaf -> spacy token alignment ------------------------------------------

def parse_string_to_nltk_tree(parse_string):
    try:
        tree = Tree.fromstring(parse_string)
    except:
        tree = Tree.fromstring(f"(ROOT {parse_string})")
    return tree

def match_leaves_to_spacy_tokens(parse_string: str, sent) -> Tuple[List[Tuple[str,int,int]], List[Any]]:
    """
    Align tree leaves to spaCy token indices for the given spaCy Span `sent`.
    Returns:
      leaf_token_infos: list of (raw_leaf, token_start_idx, token_end_idx_exclusive)
        token indices are relative to sent (0..len(sent)-1)
      problems: list of diagnostic tuples
    """

    tree = parse_string_to_nltk_tree(parse_string)
    raw_leaves = tree.leaves()
    leaves = [normalize_ptb(l) for l in raw_leaves]

    token_texts = [t.text for t in sent]
    n_tokens = len(token_texts)

    leaf_infos: List[Tuple[str, Optional[int], Optional[int]]] = []
    problems = []

    tok_cursor = 0  # next token index to attempt match at

    for i, leaf in enumerate(leaves):
        if leaf == "":
            problems.append((i, leaf, "empty_leaf"))
            leaf_infos.append((raw_leaves[i], None, None))
            continue

        matched = False

        # Try direct one-token match forward from cursor
        for j in range(tok_cursor, n_tokens):
            if token_texts[j] == leaf:
                leaf_infos.append((raw_leaves[i], j, j+1))
                tok_cursor = j + 1
                matched = True
                break

        if matched:
            continue

        # Try case-insensitive one-token match
        for j in range(tok_cursor, n_tokens):
            if token_texts[j].lower() == leaf.lower():
                leaf_infos.append((raw_leaves[i], j, j+1))
                tok_cursor = j + 1
                matched = True
                break
        if matched:
            continue

        # Try matching multi-token sequences (join up to window size)
        MAX_WINDOW = 4
        for window in range(2, MAX_WINDOW + 1):
            for j in range(tok_cursor, n_tokens - window + 1):
                candidate = " ".join(token_texts[j : j + window])
                if candidate == leaf or candidate.lower() == leaf.lower():
                    leaf_infos.append((raw_leaves[i], j, j + window))
                    tok_cursor = j + window
                    matched = True
                    break
            if matched:
                break
        if matched:
            continue

        # Try tolerant matching removing punctuation boundaries, quotes
        leaf_stripped = leaf.strip('"\'')

        for j in range(tok_cursor, n_tokens):
            if token_texts[j].strip('"\'' ).lower() == leaf_stripped.lower():
                leaf_infos.append((raw_leaves[i], j, j+1))
                tok_cursor = j + 1
                matched = True
                break
        if matched:
            continue

        # fallback: search entire sentence for first occurrence (rare)
        for j in range(0, n_tokens):
            if token_texts[j].lower() == leaf.lower():
                leaf_infos.append((raw_leaves[i], j, j+1))
                tok_cursor = j + 1
                matched = True
                problems.append((i, leaf, "matched-full-sent"))
                break
        if matched:
            continue

        # Give up for this leaf
        problems.append((i, leaf, "no-match"))
        leaf_infos.append((raw_leaves[i], None, None))

    return leaf_infos, problems

# --- token(subword) -> spacy token mapping -----------------------------------

def token_to_word_mapping_from_offsets(token_offsets: List[Tuple[int,int]], sent):
    """
    Given tokenizer offsets relative to sentence (start,end) and a spaCy Span `sent`,
    produce a mapping token_idx -> spacy_token_idx (or None).
    Uses span token.idx to get char offsets relative to full doc; adjust to sent.
    """
    # build spacy token char spans relative to sent text
    sent_start_char = sent.start_char
    spacy_spans = []
    for tok in sent:
        ws = tok.idx - sent_start_char
        we = ws + len(tok.text)
        spacy_spans.append((ws, we))

    mapping = []
    for (ts, te) in token_offsets:
        best_word = None
        best_overlap = 0
        for w_idx, (ws, we) in enumerate(spacy_spans):
            if ws is None:
                continue
            ov = max(0, min(te, we) - max(ts, ws))
            if ov > best_overlap:
                best_overlap = ov
                best_word = w_idx
        mapping.append(best_word)
    return mapping

# --- get constituents in word indices --------------------------------------

def constituents_word_spans_from_tree(parse_string: str, leaf_to_token_span: List[Tuple[str,int,int]]):
    """
    Given a parse and a mapping of leaves to spaCy token indices (start,end),
    return list of constituent spans with labels as (label, wstart, wend).
    wend is exclusive (token index in sent).
    """
    tree = parse_string_to_nltk_tree(parse_string)
    leaves = tree.leaves()
    # Precompute mapping from leaf index -> token start/end
    leaf_token_idx_pairs = []
    for i, _ in enumerate(leaves):
        _, s, e = leaf_to_token_span[i]
        leaf_token_idx_pairs.append((s, e))

    spans = []
    # for each subtree compute min start and max end across its leaves
    for subtree in tree.subtrees():
        sub_leaves = subtree.leaves()
        # find contiguous occurrence of sub_leaves in leaves list
        n = len(sub_leaves)
        found = False
        # search for subsequence index in leaves
        for i in range(len(leaves) - n + 1):
            if leaves[i:i+n] == sub_leaves:
                # compute wstart, wend using leaf_token_idx_pairs for leaves i..i+n-1
                starts = [leaf_token_idx_pairs[k][0] for k in range(i, i+n) if leaf_token_idx_pairs[k][0] is not None]
                ends = [leaf_token_idx_pairs[k][1] for k in range(i, i+n) if leaf_token_idx_pairs[k][1] is not None]
                if starts and ends:
                    wstart = min(starts)
                    wend = max(ends)
                    spans.append((subtree.label(), wstart, wend))
                else:
                    spans.append((subtree.label(), None, None))
                found = True
                break
        if not found:
            # fallback: try join-based match
            joined_sub = " ".join(sub_leaves)
            joined_leaves = " ".join(leaves)
            idx = joined_leaves.find(joined_sub)
            if idx != -1:
                start = len(joined_leaves[:idx].split())
                n = len(sub_leaves)
                starts = [leaf_token_idx_pairs[k][0] for k in range(start, start+n) if leaf_token_idx_pairs[k][0] is not None]
                ends = [leaf_token_idx_pairs[k][1] for k in range(start, start+n) if leaf_token_idx_pairs[k][1] is not None]
                if starts and ends:
                    spans.append((subtree.label(), min(starts), max(ends)))
                else:
                    spans.append((subtree.label(), None, None))
            else:
                spans.append((subtree.label(), None, None))
    return spans

import json

def load_parsed_spans_jsonl(path):
    """
    Reads a JSONL file written by export_gold_spans.
    Returns a list of sentence dicts.
    """
    data = []

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                data.append(obj)
            except json.JSONDecodeError as e:
                print(f"Error in line {i}: {e}")
                raise

    return data

# --- main alignment function -------------------------------------------------

def align_parse_and_tokenization_with_doc(
    sent,                 # spacy.tokens.Span (a single sentence)
    parse_string: str,
    tokenizer,            # PreTrainedTokenizerFast for the model, to be called on sent.text
    add_special_tokens: bool = False,
    debug: bool = False
) -> Dict[str, Any]:
    """
    Align parse (PTB string) with spaCy sentence `sent` and tokenizer subword tokens.
    Returns a dict with:
      - 'leaf_token_info': list of (leaf_text, tok_start, tok_end) where tok indices are in sent tokens
      - 'constituents': list of {label, word_span:(s,e), token_span:(t0,t1), leaves: [...]}
      - 'token_offsets': tokenizer offsets relative to sent.text
      - 'token_to_word': mapping subword_idx -> spacy token idx (or None)
      - 'problems' -> diagnostics
    """
    out = {
        "sent_text": sent.text,
        "parse_string": parse_string,
        "leaf_token_info": None,
        "constituents": [],
        "token_offsets": None,
        "token_to_word": None,
        "problems": {}
    }

    # 1) align leaves to spacy tokens
    leaf_infos, leaf_problems = match_leaves_to_spacy_tokens(parse_string, sent)
    out["leaf_token_info"] = leaf_infos
    out["problems"]["leaf_matching"] = leaf_problems

    # 2) run tokenizer on sentence text (offset mapping relative to sent.text)
    toks = tokenizer(
        sent.text,
        return_offsets_mapping=True,
        add_special_tokens=add_special_tokens,
        return_tensors=None
    )
    offsets = toks["offset_mapping"]
    out["token_offsets"] = offsets

    # 3) map subword token -> spacy token index
    token_to_word = token_to_word_mapping_from_offsets(offsets, sent)
    out["token_to_word"] = token_to_word

    # 4) compute constituent spans (word-level) and map to token spans
    const_spans = constituents_word_spans_from_tree(parse_string, leaf_infos)

    constituents = []
    for label, wstart, wend in const_spans:
        if wstart is None or wend is None:
            token_span = (None, None)
            leaves = []
        else:
            # find subword token indices overlapping word indices [wstart, wend)
            token_indices = [i for i, w in enumerate(token_to_word) if w is not None and w >= wstart and w < wend]
            if token_indices:
                token_span = (min(token_indices), max(token_indices) + 1)
            else:
                token_span = (None, None)
            # gather leaf texts
            leaves = []
            # which leaves fall into this word span? scan leaf_infos
            for li, (leaf_text, ls, le) in enumerate(leaf_infos):
                if ls is None:
                    continue
                if ls >= wstart and ls < wend:
                    leaves.append(leaf_text)
        constituents.append({
            "label": label,
            "word_span": (wstart, wend),
            "token_span": token_span,
            "leaves": leaves
        })

    out["constituents"] = constituents
    return out

def export_parsed_spans(sent_id, sent, constituents, outfile):

    # filter spans if desired
    filtered = []
    for c in constituents:
        label = c["label"].split("-")[0]  # strip PTB function tags
        start, end = c["token_span"]

        if start is None or end is None:
            continue

        # optional filtering
        if end - start <= 1:      # remove single-word spans
            continue

        filtered.append({
            "label": label,
            "start": start,
            "end": end
        })

    obj = {
        "sent_id": sent_id,
        "text": sent,
        "n_words": len(sent),
        "gold_spans": filtered
    }

    outfile.write(json.dumps(obj, ensure_ascii=False) + "\n")

if __name__=="__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", type=str, default="en")
    parsedargs = parser.parse_args()

    print("Load everything")
    if parsedargs.lang=="en":
        benepar.download("benepar_en3")
        nlp = spacy.load('en_core_web_md')
        nlp.add_pipe('benepar', config={'model': 'benepar_en3'})
        with open("data/en/test.txt", "r") as f:
            text = f.read().splitlines()

        tokenizer = AutoTokenizer.from_pretrained("tokenizers/en_babylm_BPE10K/")
    elif parsedargs.lang=="de":
        benepar.download("benepar_de2")
        nlp = spacy.load('de_core_news_md')
        nlp.add_pipe('benepar', config={'model': 'benepar_de2'})
        with open("data/de/test.txt", "r") as f:
            text = f.read().splitlines()

        tokenizer = AutoTokenizer.from_pretrained("tokenizers/german_babylm_10K/")
    elif parsedargs.lang=="zh":
        benepar.download("benepar_zh2")
        nlp = spacy.load('zh_core_web_md')
        nlp.add_pipe('benepar', config={'model': 'benepar_zh2'})
        with open("data/zh/test.txt", "r") as f:
            text = f.read().splitlines()

        tokenizer = AutoTokenizer.from_pretrained("tokenizers/chinese_babylm_10K/")

    else:
        print("Unknown language: ", parsedargs.lang)
        exit()
    
    print("Strip texts")
    text = [l.strip() for l in text]

    print("Process")
    results = []
    for i, sent_text in enumerate(tqdm(text)):
        doc = nlp(sent_text)
        sent = list(doc.sents)[0]
        parse_str = sent._.parse_string
        info = align_parse_and_tokenization_with_doc(sent, parse_str, tokenizer, add_special_tokens=False)
        results.append(info)
    #Inspect problems:
    #for r in results[:5]:
    #    print(r['problems'])
    #Inspect constituent mapping for first sentence:
    for c in results[0]['constituents'][:20]:
        print(c)

    with open(f"data/parsed/{parsedargs.lang}_test_spans.jsonl", "w", encoding="utf-8") as f:
        for i, (sent, result) in enumerate(zip(text, results)):
            export_parsed_spans(i, sent, result["constituents"], f)
    