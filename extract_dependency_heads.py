import argparse
from tree_extraction_utils import *
from transformers import AutoTokenizer
from silm.structformer_dependency_parsing import *
from silm.udgn import *
import os
import sys
import torch

def get_depheads_udgn(model, tokenizer, text, batch_size=256):
    dataloader = DataLoader(text, batch_size=batch_size, shuffle=False, num_workers=2, prefetch_factor=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trees = []

    ctx_size = getattr(
        tokenizer, "model_max_length", 96
    )
    for batch_text in tqdm(dataloader):

        inputs = tokenizer(
            batch_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=ctx_size,
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        heads = get_head_preds_for_udgn_batch(inputs["attention_mask"], outputs["heads"])

        trees.extend(heads)

    return trees

def get_depheads_sf(model, tokenizer, text, batch_size=64):
    """
    Given a udgn model, a tokenizer, and some text. 
    Extract dependency trees as produced by the model
    """
    dataloader = DataLoader(text, batch_size=batch_size, shuffle=False, num_workers=2, prefetch_factor=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trees = []

    ctx_size = getattr(
        tokenizer, "model_max_length", 96
    )
    for batch_text in tqdm(dataloader):

        inputs = tokenizer(
            batch_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=ctx_size,
        )


        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        trees.extend(outputs["dependency_heads"])

    return trees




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

    if "udgn" in parsedargs.model:
        print("Load UDGN model", parsedargs.model)
        model = UDGN.from_pretrained(parsedargs.model).to(device).eval()
        print("Extract trees")
        heads = get_depheads_udgn(model, tokenizer, gold_text)
        with open(parsedargs.outfile, "w", encoding="utf-8") as f:
            for headsent in heads:
                headsent = [str(h) for h in headsent]
                f.write(",".join(headsent))
                f.write("\n")

    elif "sf" in parsedargs.model:
        print("Load StructFormer model", parsedargs.model)
        model = StructFormerForDependencyParsing.from_pretrained(parsedargs.model).to(device).eval()
        heads = get_depheads_sf(model, tokenizer, gold_text)
        print("Print outputs")

        with open(parsedargs.outfile, "w") as f:
            for headsent in heads:
                headsent = [str(h) for h in headsent]
                f.write(",".join(headsent))
                f.write("\n")
        