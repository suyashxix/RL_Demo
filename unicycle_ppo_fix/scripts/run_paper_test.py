"""Run the upstream paper evaluation (test.py) headless with command-line model selection.

test.py cannot be told not to render (--visualize is store_true with default True), and
get_args() re-parses sys.argv, so passing --model_dir on the command line fails. This wrapper
forces visualize=False, gives the CLI only to test.py's parser, and restores the numpy scalar
aliases (np.bool etc.) that the paper's numpy 1.20 had and numpy>=1.24 removed.

Usage, from the repository root with the paper environment (see README_HANDOFF.md):
    python -u scripts/run_paper_test.py --model_dir trained_models/GST_predictor_rand --test_model 41665.pt
    python -u scripts/run_paper_test.py --model_dir trained_models/GST_predictor_non_rand --test_model 41200.pt
Results are logged to <model_dir>/test/test_<model>.log.
"""
import argparse
import os
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np

# numpy>=1.24 removed these aliases; they were exactly the builtins in the paper's numpy 1.20.
for _name, _type in (('bool', bool), ('int', int), ('float', float), ('object', object)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)

sys.path.insert(0, os.getcwd())
_parse = argparse.ArgumentParser.parse_args


def parse_args(self, args=None, namespace=None):
    # Only test.py's own parser sees the CLI; get_args() must parse its defaults.
    is_test_parser = any(a.dest == 'model_dir' for a in self._actions)
    if args is None and not is_test_parser:
        args = []
    ns = _parse(self, args, namespace)
    if is_test_parser:
        ns.visualize = False
        ns.save_slides = False
    return ns


argparse.ArgumentParser.parse_args = parse_args
runpy.run_path(os.path.join(os.getcwd(), 'test.py'), run_name='__main__')
