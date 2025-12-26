# StackFresh Implementation Summary

## Overview
StackFresh is a simple stacking-based baseline for hybrid retrieval that linearly combines scores from multiple retrieval systems (e.g., BM25 and dense retrieval).

## Implementation Details

### Core Components

1. **baselines/stackfresh.py**
   - Implements the `StackFresh` class as a PyTerrier Transformer
   - Follows the same pattern as existing baselines (GAR, QUAM, HybridCC, HybridRRF)
   - Key features:
     - Min-max score normalization per query
     - Configurable alpha/beta weights for combining retrieval systems
     - Cross-encoder budget control
     - Backfilling support for incomplete result sets
     - Progress tracking with ir_datasets logger

2. **run_stackfresh.py**
   - Standalone script for running StackFresh experiments
   - Supports command-line arguments for configuration:
     - `--dl`: TREC DL year (19 or 20)
     - `--budget`: Number of results to return
     - `--batch`: Batch size for scoring
     - `--ce`: Number of cross-encoder calls
     - `--alpha`: Weight for BM25 scores
     - `--beta`: Weight for dense retrieval scores
     - `--verbose`: Show progress bar

3. **Integration with run_hybrid.py**
   - Added StackFresh to the comparative evaluation pipeline
   - Runs alongside existing baselines (RRF, CC, ORE)

4. **Documentation**
   - Updated README.md with usage instructions
   - Provided example commands for different budgets
   - Documented configuration parameters

5. **Tests**
   - Created test_stackfresh.py with comprehensive validation
   - Tests cover:
     - Class structure and inheritance
     - Consistency with other baselines
     - Parameter validation
     - Script structure
     - Integration with existing code
     - Documentation completeness

## Design Decisions

### 1. Linear Combination Strategy
StackFresh uses a simple weighted linear combination of normalized scores:
```
combined_score = alpha * bm25_score + beta * dense_score
```

This approach is:
- Simple and interpretable
- Fast to compute
- Effective for hybrid retrieval
- Configurable via alpha/beta parameters

### 2. Score Normalization
Uses min-max scaling per query to normalize scores from different retrieval systems:
```python
def min_max_scaling(self, results):
    results = results.copy()
    results["score"] = results.groupby('qid')["score"].transform(lambda x: minmax_scale(x))
    return results
```

This ensures scores from different systems are on the same scale before combining.

### 3. Cross-Encoder Integration
- Supports budgeted cross-encoder re-ranking
- Scores top documents from the combined pool
- Batch processing for efficiency

### 4. Backfilling
- Optionally includes unscored documents at the end
- Ensures result sets meet the specified budget
- Uses monotonically decreasing scores to maintain ranking order

## Usage Examples

### Basic Usage
```bash
python3 run_stackfresh.py --budget 100 --dl 19 --ce 7 --alpha 0.5 --beta 0.5
```

### Integration in Evaluation Pipeline
```python
retriever >> StackFresh(scorer, 
                       num_results=100, 
                       df2=dense_results,
                       cross_enc_budget=7,
                       alpha=0.5,
                       beta=0.5)
```

## Testing

All tests pass successfully:
- ✓ Class structure validation
- ✓ Consistency with existing baselines
- ✓ Parameter validation
- ✓ Script structure validation
- ✓ Integration validation
- ✓ Documentation completeness

## Security

CodeQL analysis completed with no vulnerabilities found.

## Future Enhancements

Potential improvements for future work:
1. Learned weight optimization (instead of fixed alpha/beta)
2. Dynamic weight adjustment per query
3. Additional retrieval system integration
4. More sophisticated score fusion methods (e.g., rank-based fusion)

## Compatibility

StackFresh is compatible with:
- PyTerrier >= 0.11.0
- pyterrier-adaptive >= 0.1.0
- All existing ORE infrastructure
- MSMARCO-passage and TREC DL datasets
