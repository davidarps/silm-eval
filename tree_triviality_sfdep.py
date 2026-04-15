import argparse
import json
from nltk import Tree
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# project imports (same modules the other scripts use)
from silm.gpst.eval_utils import load_gold_data, evaluate_trees
from silm.structformer_dependency_parsing import *
from tree_extraction_utils import *
from tree_triviality_udgn import get_baseline_scores_for_heads, get_baseline_targets_from_headslists

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--outfile", type=str, required=True, help="json-lines file to append results")
    parsedargs = parser.parse_args()

    print("Load data")
    # keep same behavior as GPST script re: BOS/EOS tokens for comparability
    gold_text, gold_trees = load_gold_data(parsedargs.dataset, bos_tok="[CLS]", eos_tok="[SEP]")
  
    print("Load model and tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(parsedargs.tokenizer)

    model = StructFormerForDependencyParsing.from_pretrained(parsedargs.model).to(device)
    model.eval()

    print("Prepare dataloader")
    ctx_size = getattr(tokenizer, "model_max_length", 96 if ("en_babylm" in parsedargs.model or "german" in parsedargs.model) else 192)

    # DataLoader over raw text (we will tokenize per-batch)
    batch_size = 64
    dataloader = DataLoader(gold_text, batch_size=batch_size, shuffle=False, num_workers=2, prefetch_factor=2)


    print("Run model to produce predicted trees")
    pred_heads = []
    with torch.no_grad():
        for batch_text in tqdm(dataloader):
            inputs = tokenizer(
                batch_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=ctx_size,
            )

            # move tensors to device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            pred_heads.extend(outputs["dependency_heads"])

    pred_heads = [np.array(h) for h in pred_heads]
    baseline_targets, seq_lens = get_baseline_targets_from_headslists(pred_heads)
    _, corpus_level_results = get_baseline_scores_for_heads(pred_heads, baseline_targets, seq_lens)

    corpus_level_results["model"] = parsedargs.model
    print("Write outputs to", parsedargs.outfile)
    with open(parsedargs.outfile, "a") as f:
        f.write(json.dumps(corpus_level_results))
        f.write("\n")

    print("Done")