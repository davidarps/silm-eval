import json
from nltk import Tree
import argparse

# imports and registration
from silm.gpst.config import *
from silm.gpst.generative_r2d2_fast import *
from silm.gpst.data_collator import *
from silm.gpst.eval_utils import * 
from silm.gpst.beam_searcher import *
from silm.gpst.eval_utils_generative import *

import tqdm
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

from datasets import Dataset

import numpy as np

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model1", type=str)
    parser.add_argument("--model2", type=str)
    parser.add_argument("--tokenizer", type=str)
    parser.add_argument("--dataset")
    parser.add_argument("--outfile", type=str)
    parser.add_argument("--mode", type=str, choices=["gen", "io"], default="io")
    parsedargs = parser.parse_args()

    print("Load data")
    gold_text, gold_trees = load_gold_data(parsedargs.dataset, bos_tok="[CLS]", eos_tok="[SEP]")

    print("Load model and tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Putting models and data on ", device)

    model1 = GPST.from_pretrained(parsedargs.model1).to(device).eval()
    model2 = GPST.from_pretrained(parsedargs.model2).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(parsedargs.tokenizer)

    if parsedargs.mode == "gen":
        print("Prepare data for mode generative")
        gptconfig1 = GPT2Config.from_dict(model1.config.gptconfig)
        gptconfig2 = GPT2Config.from_dict(model2.config.gptconfig)
        beam_searcher1 = R2D2GenFastBeamSearcher(model1.model, config=gptconfig1, device=device)
        beam_searcher2 = R2D2GenFastBeamSearcher(model2.model, config=gptconfig2, device=device)
        print("Prepare data")

        #data_collator = GPSTDataCollator(tokenizer=tokenizer, ctx_size=192)
        #dl_inputs = tokenizer(gold_text, padding="max_length")
        #from datasets import Dataset
        #ds = Dataset.from_dict(dl_inputs) own dataloader/collator
        ds = TextDataset(parsedargs.dataset)
        collator = TextCollator(tokenizer, lambda x: (x.split(' '), ' '))
        collator_fn = collator.collate_fn
        dl = DataLoader(ds, collate_fn=collator_fn, batch_size=64)

        print("Process data model1")
        tree_inducer1 = GenerativeTreeInducer(
            model=model1.model,
            beam_searcher=beam_searcher1, 
            dataloader=dl, 
            tokenizer=tokenizer, 
            device=device)

        pred_trees1 = tree_inducer1.induce("valid")    

        print("Process data model2")
        tree_inducer2 = GenerativeTreeInducer(
            model=model2.model,
            beam_searcher=beam_searcher2, 
            dataloader=dl, 
            tokenizer=tokenizer, 
            device=device)

        pred_trees2 = tree_inducer2.induce("valid")    

        print("Compute scores")
        result_dict = evaluate_trees(pred_trees1, pred_trees2)
        
    elif parsedargs.mode == "io":
        print(f"Prepare data for mode io")
        ctx_size = getattr(tokenizer, "model_max_length", 96 if ("en_babylm" in parsedargs.model1 or "german" in parsedargs.model1) else 192)
        data_collator = GPSTDataCollator(tokenizer=tokenizer, ctx_size=ctx_size-3)
        dl_inputs = tokenizer(gold_text, padding="max_length", truncation=True, max_length=ctx_size-3)
        if "en_babylm" in parsedargs.model1:
            for i,s in enumerate(dl_inputs["input_ids"]):
                if s[-1] == 2:
                    dl_inputs["input_ids"][i][-2] = 2
                    dl_inputs["input_ids"][i][-1] = 1
                    dl_inputs["attention_mask"][i][-1] = 0
        ds = Dataset.from_dict(dl_inputs)
        dl = DataLoader(ds, collate_fn=data_collator, batch_size=128)
        splitpoint_trees1 = []
        splitpoint_trees2 = []
        from tqdm import tqdm
        for batch in tqdm(dl):
            torch.set_printoptions(profile="full")
            #print("Next batch: ---")
            #print(batch["input_ids"])
            #print("---")
            batch = {k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
            outputs1 = model1(**batch)
            outputs2 = model2(**batch)

            seq_lens = batch["masks"].sum(1)

            for i,seq_len in enumerate(seq_lens):
                tokens = tokenizer.convert_ids_to_tokens(batch['input_ids'][i,:seq_len].cpu().data.numpy())

                split_points1 = [_ for _ in reversed(outputs1.splits[i, :seq_len - 1].cpu().data.numpy())]
                splitpoint_pynode_tree1 = get_tree_from_merge_trajectory(split_points1, seq_len, tokens)[0]
                splitpoint_trees1.append(convert_pynode_tree_to_nltk_tree(splitpoint_pynode_tree1))

                split_points2 = [_ for _ in reversed(outputs2.splits[i, :seq_len - 1].cpu().data.numpy())]
                splitpoint_pynode_tree2 = get_tree_from_merge_trajectory(split_points2, seq_len, tokens)[0]
                splitpoint_trees2.append(convert_pynode_tree_to_nltk_tree(splitpoint_pynode_tree2))
        
        print("Compute scores")
        result_dict = evaluate_trees(splitpoint_trees1, splitpoint_trees2)

    
    print("Write outputs to ", parsedargs.outfile)
    # find_steps
    step1 = -1
    for splitpart in parsedargs.model1.split("/"):
        if "step_" in splitpart:
            step1 = int(splitpart[5:])
            break
    step2 = -1
    for splitpart in parsedargs.model2.split("/"):
        if "step_" in splitpart:
            step2 = int(splitpart[5:])
            break
    result_dict["step1"] = step1
    result_dict["step2"] = step2
    result_dict["model1"] = parsedargs.model1
    result_dict["model2"] = parsedargs.model2
    with open(parsedargs.outfile, "a") as f:
        f.write(json.dumps(result_dict))#, indent="\t",separators=(', ', ': ')))
        f.write("\n")
    print("Done")
