import pandas as pd
import sys


from adapted_minicons import scorer
import torch
from torch.utils.data import DataLoader
import json
import os
import argparse
from tqdm import tqdm
import re
import pickle
import numpy as np

import register_models

def main():
    """
    This function scores the ref sentences in the LibriSpeech dataset or the sentences in the EventsAdapt dataset
    :param *which_masking*
        > if set to 'original' (default) it calculates the PLL as proposed by Salazar et al. (2021)
        > if set to 'within_word_l2r' it calculates the PLL metric for a given sentence, masking out future word tokens
            for multi-token words
        > if set to 'within_word_mlm' it calculates the PLL metric for a given sentence, masking out all tokens of the
            word to which the current token belongs for multi-token words
        > if set to 'global_l2r' it calculates the PLL metric for a given sentence, masking out all future sentence tokens
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="Can be LibriSpeech, EventsAdapt or Brown")
    parser.add_argument('--model', required=True)
    parser.add_argument('--tokenizer', required=False)
    parser.add_argument('--batch_size', type=int,
                        default=4)
    parser.add_argument('--which_masking', type=str, default="original",
                        help="whether to use the original or adjusted PLL metric or not, default is 'original'."
                             "Other options are 'within_word_l2r', 'global_l2r' and 'within_word_mlm'")
    # optional out_dir
    parser.add_argument('--out_dir', type=str, default="",
                        help="if set, the results will be saved in this directory, otherwise they will be saved in "
                             "results/{dataset}/{model}/")
    parser.add_argument('--outfile', type=str, default="",
                        help="if set, the results will be saved in this exact file")
    # optional cutoff
    parser.add_argument('--cutoff', type=int, default=None,
                        help="if set, only the first n sentences will be scored. Only available for text files.")
    parser.add_argument('--raw_scores', action='store_true', default=False,
                        help="if set, the raw (per token) scores will be saved instead of sentencewise scores")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # assert args.dataset in ["LibriSpeech", "EventsAdapt", "Brown"], "dataset has to be LibriSpeech, EventsAdapt or Brown"

    tokenizer_name = args.tokenizer
    if not args.which_masking == "original":
        assert not args.model.startswith('gpt'), 'Adjusted PLL metric is only defined for MLM models!'
    if 'gpt' in args.model.lower() or 'xglm' in args.model.lower() or "alm" in args.model.lower() or "gpst" in args.model.lower() or "opt" in args.model.lower() or "thoughtbubble" in args.model.lower():
        model = scorer.IncrementalLMScorer(args.model, device=device, tokenizer_name=tokenizer_name)
    elif re.search('bert', args.model) or "udgn" in args.model or "structformer" in args.model or "sf" in args.model:
        model = scorer.MaskedLMScorer(args.model, device=device, tokenizer_name=tokenizer_name)
    else:
        raise NotImplementedError

    ########################
    # Score LibriSpeech text
    ########################

    def _apply_tokenizer_opts(sent: str) -> str: # from Salazar et al. (2021)
        sent += '.'
        sent = sent.capitalize()
        return sent

    stimuli = []

    if args.dataset == "LibriSpeech":
        with open('data/librispeech/data/test-clean.am.json') as json_file:
            corpus = json.load(json_file)
            for sent_idx, value in corpus.items():
                ref_stimulus = _apply_tokenizer_opts(value["ref"]) # Only scoring ref sentences so far
                stimuli.append([sent_idx, ref_stimulus])

    elif args.dataset == "Brown":
        with open('data/brown/brown_stimuli.pkl', 'rb') as f:
            df = pickle.load(f)
        sentences = df["sentence"].values
        sentence_ids = list(df["sentence"].index)
        for sent_idx, sent in list(zip(sentence_ids, sentences)):
            stimuli.append([sent_idx, sent])

    elif args.dataset == "EventsAdapt":
        df = pd.read_csv(os.path.abspath("data/eventsAdapt/clean_EventsAdapt_SentenceSet.csv"))
        sentences = df["Sentence"]
        sentence_ids = list(range(len(sentences)))
        for sent_idx, sent in list(zip(sentence_ids, sentences)):
            stimuli.append([sent_idx, sent])

    else: 
        # dataset is text file
        # check if file exists
        assert os.path.exists(args.dataset), f"File {args.dataset} does not exist."
        if args.dataset.endswith("json"):
            with open(args.dataset, "r") as f:
                filecontent = [json.loads(l) for l in f.read().splitlines()]
                sentences = [e["text"] for e in filecontent]
                print("Loaded ", len(sentences), " sents from json")
        else: 
            with open(args.dataset, 'r') as f:
                sentences = f.read().splitlines()
            if args.cutoff:
                sentences = sentences[:args.cutoff]
        sentence_ids = list(range(len(sentences)))
        for sent_idx, sent in list(zip(sentence_ids, sentences)):
            stimuli.append([sent_idx, sent])

    for pair in stimuli[:5]:
        print(f"{pair[0]} | {pair[1]}")
    print('\n')

    stimuli_dl = DataLoader(stimuli, batch_size=args.batch_size)
    sent_ids, stimuli, token_lengths, scores = [], [], [], []

    for batch in tqdm(stimuli_dl):
        curr_sent_idxs, curr_stimuli = batch
        if not('opt' in args.model.lower() or 'gpt' in args.model.lower() or 'xglm' in args.model.lower() or "alm" in args.model.lower() or "gpst" in args.model.lower() or "thoughtbubble" in args.model.lower()):  # if mlm model
            curr_scores, curr_token_lengths = model.sequence_score(curr_stimuli, which_masking=args.which_masking,
                                                                   reduction=lambda x: x.sum().item(),
                                                                   output_num_tokens=True,
                                                                   return_token_logps=args.raw_scores)
        else:
            curr_scores, curr_token_lengths = model.sequence_score(curr_stimuli, reduction=lambda x: x.sum().item(),
                                                                   output_num_tokens=True, 
                                                                   return_token_logps=args.raw_scores)

        if args.raw_scores:
            raw_scores = []
            for curr_score in curr_scores:
                raw_scores.append([s.item() for s in curr_score])
            curr_scores = raw_scores

        # results.extend(list(zip(sent_idxs, ref_stimuli, curr_token_lengths, curr_scores)))
        curr_sent_idxs = [int(elm) for elm in curr_sent_idxs]
        sent_ids.extend(curr_sent_idxs)
        stimuli.extend(curr_stimuli)
        token_lengths.extend(curr_token_lengths)
        scores.extend(curr_scores)

    if args.dataset == "LibriSpeech":
        results_df = pd.DataFrame({
            'sentence id': sent_ids,
            'ref sentence': stimuli,
            'PLL score': scores,
            'nr. of tokens': token_lengths
        })
    else:
        results_df = pd.DataFrame({
            'sentence id': sent_ids,
            'sentence': stimuli,
            'PLL score': scores,
            'nr. of tokens': token_lengths
        })

    ######################
    # Save result to file
    ######################

    # create results folder
    if args.dataset in ["LibriSpeech", "Brown", "EventsAdapt"]:
        savename = f"results/{args.dataset}/{args.model}/"
        os.makedirs(savename, exist_ok=True)

        # create results filename
        if re.search('bert', args.model):
            if args.which_masking == "within_word_l2r":
                savename += f"{args.dataset}_AdjustedPLL_l2r"
            elif args.which_masking == "within_word_mlm":
                savename += f"{args.dataset}_AdjustedPLL_mlm"
            elif args.which_masking == "original":
                savename += f"{args.dataset}_OriginalPLL"
            elif args.which_masking == "global_l2r":
                savename += f"{args.dataset}_AdjustedPLL_globall2r"
            else:
                raise NotImplementedError
        else:
            savename += f"{args.dataset}"
        savename += ".csv"
        
        results_df.to_csv(savename, index=False)
    else: 
        if args.outfile != "":
            outfile = args.outfile
        else:

            savename = args.out_dir
            os.makedirs(savename, exist_ok=True)
            model_slash_to__ = args.model.replace('/', '__').replace("..",".")
            outfile = f"{savename}/{model_slash_to__}_{args.which_masking}.csv"
            if "underspec" in args.model or "dyck" in args.model:
                outfile = f"{savename}/results_{args.which_masking}.csv"
            else:
                outfile = f"{savename}/babylm_test_out_{args.which_masking}.csv"


        pll_scores = results_df["PLL score"].values.round(1)
        nr_toks = results_df["nr. of tokens"].values
        nr_toks_in_corpus = sum(nr_toks)
        sentence_scores = np.exp(-pll_scores / nr_toks)
        corpus_ppl = sum(sentence_scores*nr_toks) / nr_toks_in_corpus
        #with open(outfile, "a") as f:
        #    f.write(f"{args.model}: (P)PPL of {corpus_ppl}\n")
        print("Sentence scores:", sentence_scores[:10])
        print("Toks in corpus:", nr_toks_in_corpus)
        print("corpus ppl:", corpus_ppl)
        results_df = results_df.drop(columns=["sentence"])
        results_df.to_csv(outfile, index=False)
        print(f"Saved results to {outfile}")


if __name__ == '__main__':
    main()
