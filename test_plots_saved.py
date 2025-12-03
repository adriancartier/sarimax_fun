#!/usr/bin/env python3
"""
Simple test script to verify that all plotting functions save plots.
This script checks the code structure without requiring dependencies.
"""

import re

def check_plot_saving():
    """Check that all plotting functions save their plots."""
    
    with open('sarimax_test.py', 'r') as f:
        content = f.read()
    
    # Find all plotting functions
    plot_functions = [
        'plot_monthly_comparison',
        'plot_time_series_with_exog',
        'plot_diagnostics',
        'plot_model_fit'
    ]
    
    results = {}
    
    for func_name in plot_functions:
        # Find the function definition
        func_pattern = rf'def {func_name}\(.*?\):'
        func_match = re.search(func_pattern, content, re.DOTALL)
        
        if func_match:
            # Extract function body
            start = func_match.end()
            # Find the next function definition or end of file
            next_func = re.search(r'\ndef \w+\(', content[start:])
            if next_func:
                func_body = content[start:start + next_func.start()]
            else:
                func_body = content[start:]
            
            # Check if plt.savefig is in the function body
            has_savefig = 'plt.savefig' in func_body
            results[func_name] = has_savefig
            
            print(f"{func_name}: {'✓ Saves plot' if has_savefig else '✗ Does NOT save plot'}")
        else:
            results[func_name] = False
            print(f"{func_name}: ✗ Function not found")
    
    # Summary
    all_save = all(results.values())
    print(f"\n{'=' * 60}")
    if all_save:
        print("✓ All plotting functions save their plots!")
    else:
        print("✗ Some plotting functions do not save plots")
        print("  Functions that need fixing:")
        for func, saves in results.items():
            if not saves:
                print(f"    - {func}")
    print(f"{'=' * 60}")
    
    return all_save

if __name__ == "__main__":
    check_plot_saving()

