import json
from nltk import Tree
import argparse

#print("Passed first imports ")
#print("0")
## imports and registration
from silm.gpst.config import *
from silm.gpst.generative_r2d2_fast import *
from silm.gpst.data_collator import *
from silm.gpst.eval_utils import * 

from tqdm import tqdm
import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    SchedulerType,
    get_scheduler,
)
from torch.utils.data import DataLoader


GPSTConfig.register_for_auto_class()
AutoConfig.register("gpst", GPSTConfig)
GPST.register_for_auto_class()
AutoModelForCausalLM.register(GPSTConfig, GPST)

import numpy as np


def right_branching_tree(words, label="X"):
    if len(words) == 1:
        return words[0]
    else:
        return Tree(label, [words[0], right_branching_tree(words[1:], label)])

def left_branching_tree(words, label="X"):
    if len(words) == 1:
        return words[0]
    else:
        return Tree(label, [left_branching_tree(words[:-1], label), words[-1]])
    
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str)   # e.g. "data/dyckkm/dyckkm_k64_m7_100000000.dev.json"
    parser.add_argument("--model", type=str)     # e.g. "/mnt/hpc-myproject/lmup/models/dyckkm/gpst_k64_m7_3/step_58000/model/"
    parser.add_argument("--tokenizer", type=str) # e.g. "tokenizers/dyck_64_berttok/"
    parser.add_argument("--outfile", type=str, help="json-linebyline file to which to append the output scores")   # e.g. "tmp.json" 
    parsedargs = parser.parse_args()

    print("Load data")
    gold_text, gold_trees = load_gold_data(parsedargs.dataset, bos_tok="[CLS]", eos_tok="[SEP]")

    print("Load model and tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Putting model and data on ", device)
    print(f"Load model: {parsedargs.model}")
    model = GPST.from_pretrained(parsedargs.model).to(device)
    tokenizer = AutoTokenizer.from_pretrained(parsedargs.tokenizer)

    print("Prepare data")
    
    ctx_size = getattr(tokenizer, "model_max_length", 96 if ("en_babylm" in parsedargs.model or "german" in parsedargs.model) else 192)
    data_collator = GPSTDataCollator(tokenizer=tokenizer, ctx_size=ctx_size-3)
    dl_inputs = tokenizer(gold_text, padding="max_length", truncation=True, max_length=ctx_size-3)
    from datasets import Dataset
    ds = Dataset.from_dict(dl_inputs)
    dl = DataLoader(ds, collate_fn=data_collator, batch_size=128)

    print("Process data")
    splitpoint_trees = []
    for batch in tqdm(dl):
        batch = {k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
        outputs = model(**batch)
        seq_lens = batch["masks"].sum(1)

        for i,seq_len in enumerate(seq_lens):
            split_points = [_ for _ in reversed(outputs.splits[i, :seq_len - 1].cpu().data.numpy())]
            tokens = tokenizer.convert_ids_to_tokens(batch['input_ids'][i,:seq_len].cpu().data.numpy())
            splitpoint_pynode_tree = get_tree_from_merge_trajectory(split_points, seq_len, tokens)[0]
            splitpoint_trees.append(convert_pynode_tree_to_nltk_tree(splitpoint_pynode_tree))

    print("Produce gold trees")
    left_branching_trees = []
    right_branching_trees = []
    seq_lens = [sum(m) for m in dl_inputs["attention_mask"]]
    for i, seq_len in enumerate(seq_lens):
        left_branching_trees.append(left_branching_tree(tokenizer.convert_ids_to_tokens(dl_inputs["input_ids"][i][:seq_len])))
        right_branching_trees.append(right_branching_tree(tokenizer.convert_ids_to_tokens(dl_inputs["input_ids"][i][:seq_len])))
    
    print("Compute scores")
    
    result_dict_leftbranching = evaluate_trees(left_branching_trees, splitpoint_trees)
    result_dict_rightbranching = evaluate_trees(right_branching_trees, splitpoint_trees)

    print("Write outputs")
    # find_step 
    step = -1
    for splitpart in parsedargs.model.split("/"):
        if "step_" in splitpart:
            step = int(splitpart[5:])
            break
    result_dict = {
        "model": parsedargs.model,
        "step": step, 
        "left_branching_fscore": result_dict_leftbranching["fscore_mean"],
        "right_branching_fscore": result_dict_rightbranching["fscore_mean"]
    }
    
    with open(parsedargs.outfile, "a") as f:
        f.write(json.dumps(result_dict))#, indent="\t",separators=(', ', ': ')))
        f.write("\n")
    print("Done")

