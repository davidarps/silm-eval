from datasets import Dataset
from torch.utils.data import DataLoader
from silm.gpst.data_collator import *
from silm.gpst.eval_utils import *
from tqdm import tqdm

def get_trees_gpstio(model, tokenizer, text):
    """
    Given a gpst model, a tokenizer, and some text. 
    Extract binary constituency trees as produced by the GPST autoencoder
    """

    print("Data prep")
    ctx_size = getattr(tokenizer, "model_max_length", 96)
    data_collator = GPSTDataCollator(tokenizer=tokenizer, ctx_size=ctx_size-3)
    dl_inputs = tokenizer(text, padding="max_length", truncation=True, max_length=ctx_size-3)
    if ctx_size==96:
        for i,s in enumerate(dl_inputs["input_ids"]):
            if s[-1] == 2:
                dl_inputs["input_ids"][i][-2] = 2
                dl_inputs["input_ids"][i][-1] = 1
                dl_inputs["attention_mask"][i][-1] = 0
    ds = Dataset.from_dict(dl_inputs)
    dl = DataLoader(ds, collate_fn=data_collator, batch_size=128)
    splitpoint_trees = []
    
    print("Load model and tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Putting models and data on ", device)

    # process data
    for batch in tqdm(dl):
        torch.set_printoptions(profile="full")

        batch = {k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
        outputs1 = model(**batch)
        seq_lens = batch["masks"].sum(1)
        for i,seq_len in enumerate(seq_lens):
            tokens = tokenizer.convert_ids_to_tokens(batch['input_ids'][i,:seq_len].cpu().data.numpy())
            split_points = [_ for _ in reversed(outputs1.splits[i, :seq_len - 1].cpu().data.numpy())]
            splitpoint_pynode_tree = get_tree_from_merge_trajectory(split_points, seq_len, tokens)[0]
            splitpoint_trees.append(convert_pynode_tree_to_nltk_tree(splitpoint_pynode_tree))

    return splitpoint_trees



