import argparse
from tree_extraction_utils import *
from transformers import AutoTokenizer
from silm.gpst.generative_r2d2_fast import *
from silm.structformer_constituency_parsing import *
import os
import sys
import torch

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--tokenizer", type=str)
    parser.add_argument("--dataset")
    parser.add_argument("--outfile", type=str)
    parsedargs = parser.parse_args()

    if os.path.exists(parsedargs.outfile):
        print("Outfile exists, exit")
        sys.exit(0)
    
    print("Load tokenizer, text, model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(parsedargs.tokenizer)
    gold_text, gold_trees = load_gold_data(parsedargs.dataset)

    if "gpst" in parsedargs.model:
        print("Load GPST model", parsedargs.model)
        model = GPST.from_pretrained(parsedargs.model).to(device).eval()
        print("Extract trees")
        trees = get_trees_gpstio(model, tokenizer, gold_text)
    elif "sf" in parsedargs.model:
        print("Load StructFormer model", parsedargs.model)
        model = StructFormer_In_ParserModelForConstituencyParsing.from_pretrained(parsedargs.model).to(device).eval()
        trees = get_trees_sf(model, tokenizer, gold_text)
    print("Print outputs")

    import json
    from nltk import Tree


    def tree_to_nested(t):
        if isinstance(t, str):
            return t
        return {
            "label": t.label(),
            "children": [tree_to_nested(c) for c in t]
        }


    with open(parsedargs.outfile, "w", encoding="utf-8") as f:
        json.dump(
            [tree_to_nested(tree) for tree in trees],
            f,
            ensure_ascii=False
        )
        