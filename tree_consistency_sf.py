import argparse
from transformers import AutoTokenizer
from silm.gpst.eval_utils import load_gold_data, evaluate_trees
from silm.structformer_constituency_parsing import *
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model1", type=str)
    parser.add_argument("--model2", type=str)
    parser.add_argument("--tokenizer", type=str)
    parser.add_argument("--dataset")
    parser.add_argument("--outfile", type=str)
    parsedargs = parser.parse_args()

    print("Load data, models etc.")
    tokenizer = AutoTokenizer.from_pretrained(parsedargs.tokenizer)

    gold_text, gold_trees = load_gold_data(parsedargs.dataset)

    model1 = StructFormer_In_ParserModelForConstituencyParsing.from_pretrained(parsedargs.model1)
    model2 = StructFormer_In_ParserModelForConstituencyParsing.from_pretrained(parsedargs.model2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model1.to(device).eval()
    model2.to(device).eval()

    ctx_size = getattr(
        tokenizer,
        "model_max_length",
        96 if ("en_babylm" in parsedargs.model1 or "german" in parsedargs.model1) else 192,
    )
    print("Context size: ", ctx_size)
    print("Build dataloader")
    batch_size = 64  # adjust if needed
    dataloader = DataLoader(gold_text, batch_size=batch_size, shuffle=False)

    trees1 = []
    trees2 = []

    with torch.no_grad():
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

            outputs1 = model1(**inputs, tokens=tokens)
            outputs2 = model2(**inputs, tokens=tokens)

            trees1.extend(outputs1["constituency_trees"])
            trees2.extend(outputs2["constituency_trees"])

    print("Compute scores")
    result_dict = evaluate_trees(trees1, trees2)
    print(result_dict)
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
