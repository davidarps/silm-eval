import argparse
from tree_extraction_utils import *
from transformers import AutoTokenizer
from silm.structformer_dependency_parsing import *
from silm.udgn import *
import os
import sys
import torch

def get_deptrees_udgn(model, tokenizer, text, batch_size=128):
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

        tokens = [
            tokenizer.convert_ids_to_tokens(inputs["input_ids"][i])
            for i in range(len(batch_text))
        ]
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        heads = outputs["heads"]
        treelines = []
        heads = get_head_preds_for_udgn_batch(inputs["attention_mask"], heads)
        for toksent, headsent in zip(tokens, heads):
            for (tok, head) in zip(toksent, headsent):
                treelines.append("\t".join([tok, "None", str(head)]))
            treelines.append("\n")
        trees.extend(treelines)

    return trees

def get_deptrees_sf(model, tokenizer, text, batch_size=64):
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

        tokens = [
            tokenizer.convert_ids_to_tokens(inputs["input_ids"][i])
            for i in range(len(batch_text))
        ]
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs, tokens=tokens)
        trees.extend(outputs["dependency_trees"])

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
        treelines = get_deptrees_udgn(model, tokenizer, gold_text)
        with open(parsedargs.outfile, "w", encoding="utf-8") as f:
            for tree in treelines:
                f.write(tree)
                f.write("\n")

    elif "sf" in parsedargs.model:
        print("Load StructFormer model", parsedargs.model)
        model = StructFormerForDependencyParsing.from_pretrained(parsedargs.model).to(device).eval()
        heads = get_deptrees_sf(model, tokenizer, gold_text)
        print("Print outputs")

        with open(parsedargs.outfile, "w") as f:
            for tree in heads:
                f.write(tree.to_conll(3))
                f.write("\n\n")
        