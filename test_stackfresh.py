"""
Unit tests for StackFresh baseline.

This test file validates the StackFresh implementation without requiring
full dataset downloads or model weights.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_stackfresh_structure():
    """Test that StackFresh has the correct structure and methods."""
    # Import without dependencies installed - just checking structure
    import ast
    import inspect
    
    with open('baselines/stackfresh.py', 'r') as f:
        tree = ast.parse(f.read())
    
    # Find the StackFresh class
    class_found = False
    methods_found = []
    
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'StackFresh':
            class_found = True
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods_found.append(item.name)
    
    assert class_found, "StackFresh class not found"
    assert '__init__' in methods_found, "__init__ method not found"
    assert 'transform' in methods_found, "transform method not found"
    assert 'min_max_scaling' in methods_found, "min_max_scaling method not found"
    assert '_drop_docnos_from_counters' in methods_found, "_drop_docnos_from_counters method not found"
    
    print("✓ StackFresh class structure is correct")


def test_stackfresh_consistency_with_baselines():
    """Test that StackFresh follows the same pattern as other baselines."""
    import ast
    
    baselines = ['baselines/hybrid_cc.py', 'baselines/hybrid_rrf.py', 'baselines/stackfresh.py']
    
    for baseline_file in baselines:
        with open(baseline_file, 'r') as f:
            tree = ast.parse(f.read())
        
        has_transformer_parent = False
        has_transform_method = False
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # Check if it inherits from pt.Transformer
                for base in node.bases:
                    if isinstance(base, ast.Attribute) and base.attr == 'Transformer':
                        has_transformer_parent = True
                
                # Check for transform method
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == 'transform':
                        has_transform_method = True
        
        assert has_transformer_parent, f"{baseline_file} does not inherit from Transformer"
        assert has_transform_method, f"{baseline_file} does not have transform method"
    
    print("✓ StackFresh is consistent with other baselines")


def test_stackfresh_parameters():
    """Test that StackFresh __init__ has expected parameters."""
    import ast
    
    with open('baselines/stackfresh.py', 'r') as f:
        tree = ast.parse(f.read())
    
    init_params = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'StackFresh':
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == '__init__':
                    init_params = [arg.arg for arg in item.args.args]
    
    expected_params = ['self', 'scorer', 'num_results', 'cross_enc_budget', 
                      'df2', 'batch_size', 'backfill', 'verbose', 'alpha', 'beta']
    
    for param in expected_params:
        assert param in init_params, f"Expected parameter '{param}' not found in __init__"
    
    print("✓ StackFresh parameters are correct")


def test_run_stackfresh_script():
    """Test that run_stackfresh.py has correct structure."""
    import ast
    
    with open('run_stackfresh.py', 'r') as f:
        content = f.read()
        tree = ast.parse(content)
    
    # Check for key imports
    assert 'StackFresh' in content, "StackFresh not imported in run_stackfresh.py"
    assert 'argparse' in content, "argparse not imported"
    assert 'pt.Experiment' in content, "PyTerrier Experiment not used"
    
    # Check for argument parser
    has_parser = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'ArgumentParser':
                has_parser = True
    
    assert has_parser, "ArgumentParser not found in run_stackfresh.py"
    
    print("✓ run_stackfresh.py structure is correct")


def test_integration_with_run_hybrid():
    """Test that run_hybrid.py correctly imports and uses StackFresh."""
    with open('run_hybrid.py', 'r') as f:
        content = f.read()
    
    assert 'from baselines.stackfresh import StackFresh' in content, \
        "StackFresh not imported in run_hybrid.py"
    assert 'StackFresh(' in content, "StackFresh not instantiated in run_hybrid.py"
    assert 'stackfresh_bm25_tct' in content, "StackFresh not in experiment names"
    
    print("✓ run_hybrid.py correctly integrates StackFresh")


def test_readme_documentation():
    """Test that README includes StackFresh documentation."""
    with open('README.md', 'r') as f:
        content = f.read()
    
    assert 'StackFresh' in content, "StackFresh not documented in README"
    assert 'run_stackfresh.py' in content, "run_stackfresh.py not mentioned in README"
    assert '--alpha' in content and '--beta' in content, \
        "Alpha and beta parameters not documented"
    
    print("✓ README.md includes StackFresh documentation")


if __name__ == '__main__':
    print("Running StackFresh tests...\n")
    
    try:
        test_stackfresh_structure()
        test_stackfresh_consistency_with_baselines()
        test_stackfresh_parameters()
        test_run_stackfresh_script()
        test_integration_with_run_hybrid()
        test_readme_documentation()
        
        print("\n✅ All tests passed!")
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
