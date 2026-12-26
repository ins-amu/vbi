"""VBI test suite runner — collects and executes all short and long tests."""
import os
import argparse
import sys


def run_tests(category=None):
    """
    Run tests with optional category filtering.

    The tests run with pytest in a separate process, so tests that need a
    missing optional package are skipped.

    Args:
        category (str): Test category to run ('short', 'long', 'fast', 'slow', or None for all)

    Returns:
        int: The pytest exit code, 0 if no test failed.
    """
    return run_with_pytest(category)


def run_with_pytest(category=None):
    """
    Run tests using pytest with category filtering.
    
    Args:
        category (str): Test category to run ('short', 'long', 'fast', 'slow', or None for all)
    """
    import subprocess
    import sys
    
    test_dir = os.path.dirname(__file__)
    cmd = [sys.executable, "-m", "pytest", test_dir, "-v"]
    
    if category:
        if category.lower() in ['short', 'fast']:
            cmd.extend(["-m", "short"])
        elif category.lower() in ['long', 'slow']:
            cmd.extend(["-m", "long"])
        elif category == 'not-long':
            cmd.extend(["-m", "not long"])
        elif category == 'not-short':
            cmd.extend(["-m", "not short"])
        else:
            print(f"Warning: Unknown category '{category}'. Running all tests.")
    
    # Add duration reporting
    cmd.extend(["--durations=10"])
    
    print(f"Running command: {' '.join(cmd)}")
    print("Note: For best results, run tests in the 'vbidevelop' conda environment")
    print("      to ensure all dependencies are available and tests don't get skipped.")
    print()
    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run VBI test suite")
    parser.add_argument(
        "--category", 
        choices=["short", "long", "fast", "slow", "not-long", "not-short", "all"],
        default="all",
        help="Test category to run (default: all)"
    )
    parser.add_argument(
        "--use-pytest", 
        action="store_true",
        help="Kept for compatibility: the tests always run with pytest"
    )
    
    args = parser.parse_args()
    
    category = None if args.category == "all" else args.category
    
    sys.exit(run_tests(category))
