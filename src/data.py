"""WikiText-2, C4 and Pile loading: text joined, tokenized once, cut into non-overlapping windows.

BOS fix (2026-12-08): tokenizers that add a BOS token (Llama, Gemma) used to get it only at the start of
window 1, so every later window began mid-text with no BOS. Now every window is BOS + (seq_len - 1) text
tokens. Tokenizers that add no BOS (Qwen3) are tokenized exactly as before, so their windows are unchanged.
Set BOS_EVERY_WINDOW = False (sensitivity_pipeline.py --no-bos-fix) to reproduce the old ver1 windows.
"""
from typing import Optional

import torch
from datasets import load_dataset

BOS_EVERY_WINDOW = True


def adds_bos(tokenizer) -> bool:
    """True if the tokenizer puts a BOS token in front of the text by default."""
    bos = tokenizer.bos_token_id
    ids = tokenizer("a").input_ids
    return bos is not None and len(ids) > 0 and ids[0] == bos


def to_windows(tokenizer, text: str, seq_len: int, max_windows: Optional[int] = None) -> torch.LongTensor:
    """Tokenize once; non-overlapping windows [n, seq_len], each starting with BOS when the tokenizer uses one."""
    if BOS_EVERY_WINDOW and adds_bos(tokenizer):
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        n = ids.numel() // (seq_len - 1)
        body = ids[: n * (seq_len - 1)].reshape(n, seq_len - 1)
        windows = torch.cat([torch.full((n, 1), tokenizer.bos_token_id, dtype=body.dtype), body], dim=1)
        # a literal BOS string in the text would still map to the BOS id; every window must hold exactly one, at position 0
        assert (windows == tokenizer.bos_token_id).sum(1).eq(1).all(), "text contains a BOS token: windows would have two"
    else:  # old path, byte-for-byte: no-BOS tokenizers (Qwen3) and --no-bos-fix
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        n = ids.numel() // seq_len
        windows = ids[: n * seq_len].reshape(n, seq_len)
    return windows if max_windows is None else windows[:max_windows]


def load_wikitext2(tokenizer, split: str = "test", seq_len: int = 2048,
                   max_windows: Optional[int] = None) -> torch.LongTensor:
    """Tokenize the whole split once; return non-overlapping windows [n, seq_len] (see to_windows)."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return to_windows(tokenizer, "\n\n".join(ds["text"]), seq_len, max_windows)


def load_c4(tokenizer, seq_len: int = 2048, max_windows: Optional[int] = 256, split: str = "validation") -> torch.LongTensor:
    """C4 as in GPTQ: first 1100 documents of shard 0 of the split joined by spaces, non-overlapping windows."""
    f = {"validation": "en/c4-validation.00000-of-00008.json.gz", "train": "en/c4-train.00000-of-01024.json.gz"}[split]
    ds = load_dataset("allenai/c4", data_files={split: f}, split=split)
    return to_windows(tokenizer, " ".join(ds[:1100]["text"]), seq_len, max_windows)


PILE = {"pilecc": "Pile-CC", "owt2": "OpenWebText2", "stackex": "StackExchange", "github": "Github", "wiki": "Wikipedia (en)",
        "uspto": "USPTO Backgrounds", "pmc": "PubMed Central", "freelaw": "FreeLaw", "arxiv": "ArXiv", "pubmed": "PubMed Abstracts"}


def load_pile(tokenizer, domain: str, part: str, seq_len: int = 2048, max_windows: Optional[int] = None) -> torch.LongTensor:
    """One Pile domain from NeelNanda/pile-10k; part 'calib' takes even-indexed docs, 'eval' odd-indexed, so they never share a doc."""
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    docs = [t for t, m in zip(ds["text"], ds["meta"]) if m["pile_set_name"] == PILE[domain]]
    return to_windows(tokenizer, "\n\n".join(docs[{"calib": 0, "eval": 1}[part]::2]), seq_len, max_windows)


def load_text(tokenizer, name: str, calib: bool, seq_len: int = 2048, max_windows: Optional[int] = None) -> torch.LongTensor:
    """Calibration (train side) or evaluation (test side) windows for wikitext, c4 or a PILE domain key."""
    if name == "wikitext":
        return load_wikitext2(tokenizer, split="train" if calib else "test", seq_len=seq_len, max_windows=max_windows)
    if name == "wikitext_val":  # the validation split (the ground-truth text): g1 on the very windows run_gt averages over
        return load_wikitext2(tokenizer, split="validation", seq_len=seq_len, max_windows=max_windows)
    if name == "c4":
        return load_c4(tokenizer, seq_len=seq_len, max_windows=max_windows, split="train" if calib else "validation")
    return load_pile(tokenizer, name, "calib" if calib else "eval", seq_len, max_windows)
