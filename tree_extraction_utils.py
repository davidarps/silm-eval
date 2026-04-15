from datasets import Dataset
from torch.utils.data import DataLoader
from silm.gpst.data_collator import *
from silm.gpst.eval_utils import *
from tqdm import tqdm
from itertools import chain
import json
from nltk import Tree
from nltk.metrics import precision, recall, f_measure
from silm.gpst.eval_utils import * 
import pandas as pd 
from pathlib import Path
from collections import defaultdict
from nltk import Tree
from tree_extraction_utils import *
from ufal.chu_liu_edmonds import chu_liu_edmonds
import numpy as np
from nltk.parse.dependencygraph import DependencyGraph


def get_trees_gpstio(model, tokenizer, text):
    """
    Given a gpst model, a tokenizer, and some text. 
    Extract binary constituency trees as produced by the GPST autoencoder
    """

    print("Data prep")
    ctx_size = getattr(tokenizer, "model_max_length", 96)
    data_collator = GPSTDataCollator(tokenizer=tokenizer, ctx_size=ctx_size-3)
    dl_inputs = tokenizer(text, padding="max_length", truncation=True, max_length=ctx_size-3)
    if ctx_size==96:
        for i,s in enumerate(dl_inputs["input_ids"]):
            if s[-1] == 2:
                dl_inputs["input_ids"][i][-2] = 2
                dl_inputs["input_ids"][i][-1] = 1
                dl_inputs["attention_mask"][i][-1] = 0
    ds = Dataset.from_dict(dl_inputs)
    dl = DataLoader(ds, collate_fn=data_collator, batch_size=128)
    splitpoint_trees = []
    
    print("Load model and tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Putting models and data on ", device)

    # process data
    for batch in tqdm(dl):
        torch.set_printoptions(profile="full")

        batch = {k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
        outputs1 = model(**batch)
        seq_lens = batch["masks"].sum(1)
        for i,seq_len in enumerate(seq_lens):
            tokens = tokenizer.convert_ids_to_tokens(batch['input_ids'][i,:seq_len].cpu().data.numpy())
            split_points = [_ for _ in reversed(outputs1.splits[i, :seq_len - 1].cpu().data.numpy())]
            splitpoint_pynode_tree = get_tree_from_merge_trajectory(split_points, seq_len, tokens)[0]
            splitpoint_trees.append(convert_pynode_tree_to_nltk_tree(splitpoint_pynode_tree))

    return splitpoint_trees

def get_trees_sf(model, tokenizer, text, batch_size=64):
    dataloader = DataLoader(text, batch_size=batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trees = []

    ctx_size = getattr(
        tokenizer, "model_max_length", 96
    )
    brackets_open =  ['(', 'Ġ(']
    brackets_close = [')', 'Ġ)']
    for batch_text in tqdm(dataloader):

        inputs = tokenizer(
            batch_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=ctx_size,
        )

        tokens = [
            tokenizer.convert_ids_to_tokens(inputs["input_ids"][i])
            for i in range(len(batch_text))
        ]
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs, tokens=tokens)
        trees.extend(outputs["constituency_trees"])

    return trees

def get_head_preds_for_udgn_batch(attention_mask, heads):
    all_preds = []
    for i in range(attention_mask.shape[0]):
        seq_len = attention_mask[i].sum()
        head = heads[i][:seq_len,:seq_len].clone().squeeze(0).detach().cpu().numpy()
        weights = np.log(head + 1e-9).astype(np.float64)
        pred = dms(weights)
        roots = [i for i,t in enumerate(pred) if i==t]
        assert len(roots) == 1, f"several roots: {i}, {heads}"
        root = roots[0]
        pred = [p+1 for p in pred]
        pred[root] = 0
        all_preds.append(pred)
    return all_preds

def dms(weights):
    weights = np.pad(weights, ((1, 0), (1, 0)), mode='constant')
    best_score = -np.inf
    best_heads = None
    for i in range(1, weights.shape[0]):
        W = weights.copy()
        W[:, 0] = np.nan
        W[i, 0] = 0.
        heads, tree_score = chu_liu_edmonds(W)
        if tree_score > best_score:
            best_score = tree_score
            best_heads = heads
    heads = np.array(best_heads) - 1
    pred = heads[1:]
    pred[pred == -1] = np.arange(pred.shape[0])[pred == -1]
    return pred

def get_uas_on_corpus(all_heads_1, all_heads_2, seq_lens):
    # go over sentences
    same_head_count = []
    for s1, s2 in zip(all_heads_1, all_heads_2):
        same_head_count.append((s1==s2).sum())
    # aggregate at corpus level
    same_head_count = np.array(same_head_count)
    seq_lens = np.array(seq_lens)
    return same_head_count.sum() / seq_lens.sum()

def nested_to_tree(obj):
    if isinstance(obj, str):
        return obj
    return Tree(
        obj["label"],
        [nested_to_tree(c) for c in obj["children"]]
    )

def load_const_tree_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [nested_to_tree(obj) for obj in data]



def load_dep_tree_file(filename):
    trees = []

    with open(filename, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # Split sentences (graphs)
    blocks = content.split("\n\n")

    for block in blocks:
        if not block.strip():
            continue

        dg = DependencyGraph(block)
        trees.append(dg)

    return trees

def load_all_induced_trees(filter=None):
    """
    # Filter is a list. If it exists, must find at least one element in the filepaths
    """
    RESULTS_DIR = Path("results/induced_trees")

    paths = chain(
        RESULTS_DIR.glob("*.json"),
        RESULTS_DIR.glob("*.conll"),
    )

    lang2model2trees_val = defaultdict(dict)
    lang2model2trees_gen = defaultdict(dict)
    natlang2model2trees = defaultdict(dict)

    from tqdm import tqdm

    for file_path in tqdm(list(paths)):

        filename = file_path.stem
        parts = filename.split("_")

        if filter:
            if all(fi not in filename for fi in filter):
                continue
        try:
            if file_path.suffix == ".json":
                trees = load_const_tree_file(file_path)
            elif file_path.suffix == ".conll":
                trees = load_dep_tree_file(file_path)
                parts[1] = parts[1].replace("sf", "sfdep")
            else:
                continue
        except Exception:
            print("Error reading ", file_path)
            print("Skip this file")
            continue


        # Case 1: simple language case: de_sf_1.txt
        # format: lang_model_index
        if len(parts) == 3:
            lang, model, idx = parts
            model_key = f"{model}_{idx}"
            natlang2model2trees[lang][model_key] = trees

        # Case 2: dyck style: dyck-k1_gpst_1_val.txt
        # format: lang_model_index_split
        elif len(parts) == 4:
            lang, model, idx, split = parts
            model_key = f"{model}_{idx}"

            if split == "val":
                lang2model2trees_val[lang][model_key] = trees
            elif split == "gen":
                lang2model2trees_gen[lang][model_key] = trees

        else:
            raise ValueError(f"Unexpected filename format: {filename}")

    # Convert defaultdicts to normal dicts if desired
    lang2model2trees_val = dict(lang2model2trees_val)
    lang2model2trees_gen = dict(lang2model2trees_gen)
    natlang2model2trees = dict(natlang2model2trees)
    return {
        "val": lang2model2trees_val,
        "gen": lang2model2trees_gen,
        "nat": natlang2model2trees
    }


# iterate over extracted trees
# get spans for each tree
# get contingencies

def make_sent_level_contingency_table(span1,span2,span3):
    contingency_sent_level = {
        "001": len((span3 - span2) - span1),
        "010": len((span2 - span1) - span3),
        "011": len((span2 & span3) - span1),
        "100": len((span1 - span2) - span3),
        "101": len((span1 & span3) - span2),
        "110": len((span1 & span2) - span3),
        "111": len(span1 & span2 & span3),     
    }
    assert len(span1 | span2 | span3) == sum(contingency_sent_level.values())
    return contingency_sent_level

def stats_for_tree_triplets_const(trees1, trees2, trees3):
    contingencies = []
    metrics = []
    contingencies_by_span_size = []
    for tree1, tree2, tree3 in zip(trees1,trees2,trees3):
        span1 = get_spans(tree1)
        span2 = get_spans(tree2)
        span3 = get_spans(tree3)

        assert tree1.leaves() == tree2.leaves() == tree3.leaves()
        contingency_sent_level = make_sent_level_contingency_table(span1,span2,span3)

        metrics_sent_level = {
            "sent_len":  len(tree1.leaves()),
            "precision_12": precision(span1,span2),
            "recall_12": recall(span1,span2),
            "fscore_12": f_measure(span1,span2),
            "precision_13": precision(span1,span3),
            "recall_13": recall(span1,span3),
            "fscore_13": f_measure(span1,span3),
            "precision_23": precision(span2,span3),
            "recall_23": recall(span2,span3),
            "fscore_23": f_measure(span2,span3),
        }

        contingencies_by_span_size_sent_level = dict()
        span_sizes = {s[1]-s[0] for s in span1 | span2 | span3}
        for span_size in span_sizes:
            span1_filtered = {s for s in span1 if s[1]-s[0]== span_size}
            span2_filtered = {s for s in span2 if s[1]-s[0]== span_size}
            span3_filtered = {s for s in span3 if s[1]-s[0]== span_size}
            contingencies_by_span_size_sent_level[span_size] = make_sent_level_contingency_table(
                span1_filtered,
                span2_filtered,
                span3_filtered
            )
        contingencies.append(contingency_sent_level)
        metrics.append(metrics_sent_level)
        contingencies_by_span_size.append(contingencies_by_span_size_sent_level)
    return {
        "contingencies": contingencies,
        "metrics": pd.DataFrame(metrics),
        "contingencies_by_span_size": contingencies_by_span_size
    }
