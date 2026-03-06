import argparse
import json
from nltk import Tree
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# project imports (same modules the other scripts use)
from silm.gpst.eval_utils import load_gold_data, evaluate_trees
from silm.structformer_constituency_parsing import StructFormer_In_ParserModelForConstituencyParsing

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

    model = StructFormer_In_ParserModelForConstituencyParsing.from_pretrained(parsedargs.model).to(device)
    model.eval()

    print("Prepare dataloader")
    ctx_size = getattr(tokenizer, "model_max_length", 96 if ("en_babylm" in parsedargs.model or "german" in parsedargs.model) else 192)

    # DataLoader over raw text (we will tokenize per-batch)
    batch_size = 64
    dataloader = DataLoader(gold_text, batch_size=batch_size, shuffle=False)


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

            # convert ids to tokens per example (for leaves)
            tokens = [
                tokenizer.convert_ids_to_tokens(inputs["input_ids"][i])
                for i in range(len(batch_text))
            ]

            # move tensors to device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs, tokens=tokens)
            # model returns a Masked-like output dataclass — we put constituency trees there
            # depending on your model wrapper this may be outputs.constituency_trees or outputs["constituency_trees"]
            # support both access patterns:
            if hasattr(outputs, "constituency_trees"):
                batch_trees = outputs.constituency_trees
            elif isinstance(outputs, dict) and "constituency_trees" in outputs:
                batch_trees = outputs["constituency_trees"]
            else:
                # fallback: if model returns a tuple (output, state), try to extract state
                if isinstance(outputs, tuple) and len(outputs) == 2 and isinstance(outputs[1], dict):
                    batch_trees = outputs[1].get("nltk_tree") or outputs[1].get("constituency_trees") or []
                else:
                    raise RuntimeError("Could not find constituency trees in model output. "
                                       "Check the model return type / wrapper.")
            pred_trees.extend(batch_trees)

    # Produce left/right branching baselines using tokenized inputs (max-length padded)
    print("Produce gold tokenization for baseline trees")
    dl_inputs = tokenizer(gold_text, padding="max_length", truncation=True, max_length=ctx_size)
    seq_lens = [sum(m) for m in dl_inputs["attention_mask"]]

    left_branching_trees = []
    right_branching_trees = []
    for i, seq_len in enumerate(seq_lens):
        ids = dl_inputs["input_ids"][i][:seq_len]
        toks = tokenizer.convert_ids_to_tokens(ids)
        left_branching_trees.append(left_branching_tree(toks))
        right_branching_trees.append(right_branching_tree(toks))

    # Compute scores vs model-predicted trees
    print("Compute scores")
    result_left = evaluate_trees(left_branching_trees, pred_trees)
    result_right = evaluate_trees(right_branching_trees, pred_trees)

    # Consolidate results and write to outfile
    # extract step if present in model path
    step = -1
    for part in parsedargs.model.split("/"):
        if "step_" in part:
            try:
                step = int(part.split("step_")[-1])
                break
            except Exception:
                pass

    result_dict = {
        "model": parsedargs.model,
        "step": step,
        "left_branching_fscore": result_left.get("fscore_mean"),
        "right_branching_fscore": result_right.get("fscore_mean"),
    }

    print("Write outputs to", parsedargs.outfile)
    with open(parsedargs.outfile, "a") as f:
        f.write(json.dumps(result_dict))
        f.write("\n")

    print("Done")