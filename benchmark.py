#!/usr/bin/env python3
"""Entry point script for the benchmark runner."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
