import argparse
import json
from nltk import Tree
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# project imports (same modules the other scripts use)
from silm.gpst.eval_utils import load_gold_data, evaluate_trees
from silm.udgn import *
from tree_extraction_utils import *

def get_baseline_targets_from_headslists(all_heads):
    seq_lens = []
    baselines = {
        "first_token_is_head": [],
        "last_token_is_head": [],
        "previous_is_head": [],
        "next_is_head": []
    }

    for heads in tqdm(all_heads):
        seq_len = len(heads)
        seq_lens.append(seq_len)
        ## Different baselines
        # first token is head of everything
        baselines["first_token_is_head"].append(torch.ones(seq_len, dtype=int))
        # last token is head of everything
        baselines["last_token_is_head"].append(torch.ones(seq_len, dtype=int)* seq_len)
        # each token depends on previous token
        baselines["previous_is_head"].append(torch.arange(seq_len))
        # each token depends on next token
        next_is_head = torch.arange(seq_len)+2
        next_is_head[-1] = 0
        baselines["next_is_head"].append(next_is_head)
    return baselines, seq_lens

def get_baseline_scores_for_heads(all_heads, baseline_targets, seq_lens):
    # build result dict structure
    sentence_level_results = {}
    for bl in baseline_targets:
        sentence_level_results[bl] = []
    err_ctr = 0
    # go over sentences
    for i, heads in enumerate(all_heads):
        pred_heads = torch.tensor(heads)
        seq_len = seq_lens[i]

        # scores per baseline, on sentence level (div. by length)
        for bl in baseline_targets:
            bl_tgt = baseline_targets[bl][i]
            if not bl_tgt.shape == pred_heads.shape:
                err_ctr += 1
                sentence_level_results[bl].append(-1)
            else:
                sent_score = (bl_tgt==pred_heads).sum().item() / seq_len
                sentence_level_results[bl].append(sent_score)

    print(f"Got {err_ctr} errors!")
    # get corpus level results
    print("Build dataframe")
    model_res_df = pd.DataFrame(sentence_level_results)
    targets = list(model_res_df.columns)
    model_res_df["seq_lens"] = seq_lens

    corpus_level_results = dict()
    # print("Go over baseline targets", targets)
    for bl in baseline_targets:
        corpus_level_results[bl] = (model_res_df[bl] * model_res_df["seq_lens"]).sum() / model_res_df["seq_lens"].sum()
        #print(f'{bl}\t{corpus_level_results[bl]}')

    return sentence_level_results, corpus_level_results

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

    #gold_text = gold_text[:1000]
    #gold_trees = gold_trees[:1000]
    

    print("Load model and tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(parsedargs.tokenizer)

    model = UDGN.from_pretrained(parsedargs.model).to(device)
    model.eval()

    print("Prepare dataloader")
    ctx_size = getattr(tokenizer, "model_max_length", 96 if ("en_babylm" in parsedargs.model or "german" in parsedargs.model) else 192)

    # DataLoader over raw text (we will tokenize per-batch)
    batch_size = 256
    dataloader = DataLoader(gold_text, batch_size=batch_size, shuffle=False, num_workers=2, prefetch_factor=2)


    print("Run model to produce predicted trees")
    pred_trees = []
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
            pred_trees.extend(get_head_preds_for_udgn_batch(inputs["attention_mask"], outputs["heads"]))

    baseline_targets, seq_lens = get_baseline_targets_from_headslists(pred_trees)
    _, corpus_level_results = get_baseline_scores_for_heads(pred_trees, baseline_targets, seq_lens)

    corpus_level_results["model"] = parsedargs.model
    print("Write outputs to", parsedargs.outfile)
    with open(parsedargs.outfile, "a") as f:
        f.write(json.dumps(corpus_level_results))
        f.write("\n")

    print("Done")