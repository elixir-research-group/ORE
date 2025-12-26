"""
Run StackFresh baseline for hybrid retrieval evaluation.

This script demonstrates how to use the StackFresh baseline method
for combining BM25 and dense retrieval results.
"""

import pyterrier as pt
import pyterrier_alpha as pta
from ir_measures import nDCG, R
from baselines.stackfresh import StackFresh
from pyterrier_dr import FlexIndex, TasB, TctColBert, NumpyIndex
from pyterrier_t5 import MonoT5ReRanker
import torch
import argparse
import pandas as pd

parser = argparse.ArgumentParser(description='Run StackFresh baseline evaluation')
parser.add_argument("--dl", type=int, default=19, help="TREC DL year (19 or 20)")
parser.add_argument("--budget", type=int, default=100, help="Budget (number of results)")
parser.add_argument("--batch", type=int, default=16, help="Batch size for scoring")
parser.add_argument("--ce", type=int, default=7, help="Number of cross encoder calls")
parser.add_argument("--alpha", type=float, default=0.5, help="Weight for BM25 scores")
parser.add_argument("--beta", type=float, default=0.5, help="Weight for dense retrieval scores")
parser.add_argument("--verbose", action="store_true", help="Show progress bar")

args = parser.parse_args()

# Initialize PyTerrier if not already started
if not pt.started():
    pt.init()

dataset = pt.get_dataset('irds:msmarco-passage')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Initialize retrievers
retriever = pt.terrier.Retriever.from_dataset('msmarco_passage', 'terrier_stemmed', wmodel='BM25', num_results=args.budget)

# Initialize dense retriever (TCT-ColBERT)
tct_retriever = (TctColBert('castorini/tct_colbert-v2-hnp-msmarco') >>
                 NumpyIndex('<path to tct index>', verbose=False, cuda=False))

# Initialize cross-encoder scorer
scorer = pt.text.get_text(dataset, 'text') >> MonoT5ReRanker(verbose=False, batch_size=args.batch)

# Load evaluation dataset
eval_dataset = pt.get_dataset(f'irds:msmarco-passage/trec-dl-20{args.dl}/judged')

print(f"Evaluating StackFresh with budget={args.budget}, ce={args.ce}, alpha={args.alpha}, beta={args.beta}")

# Get dense retrieval results
tct_res = tct_retriever(eval_dataset.get_topics())

# Create save directory
save_dir = f"runs/hybrid/dl{args.dl}/stackfresh/"

# Run evaluation
result = pt.Experiment(
    [retriever >> StackFresh(scorer, 
                             num_results=args.budget, 
                             df2=tct_res,
                             cross_enc_budget=args.ce,
                             alpha=args.alpha,
                             beta=args.beta,
                             verbose=args.verbose)],
    eval_dataset.get_topics(),
    eval_dataset.get_qrels(),
    [nDCG@10, nDCG@args.budget, R(rel=2)@args.budget],
    names=[f"stackfresh_bm25_tct.c{args.budget}"],
    save_dir=save_dir,
    save_mode='reuse'
)

print("\nResults:")
print(result.T)
