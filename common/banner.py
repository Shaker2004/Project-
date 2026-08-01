#!/usr/bin/env python3
"""
banner.py -- shared startup banner. Every runnable script in this project
(everything with a `if __name__ == "__main__":` block, plus the Ryu app's
__init__ since ryu-manager has no such block) calls print_banner() first,
so the author/project identity is the first thing printed no matter which
entry point is run.
"""

AUTHOR = "S. Alshreef"
PROJECT = "Deep Q-Learning project"


def print_banner(script_path: str = None):
    width = 60
    print("=" * width)
    print(AUTHOR)
    print(PROJECT)
    if script_path:
        try:
            from pathlib import Path
            print(f"Module: {Path(script_path).name}")
        except Exception:
            pass
    print("Start...")
    print("=" * width)
