"""Pytest configuration for InvestOPak Module 1."""
import sys
from pathlib import Path

# Add 'module 1 technical and fundamental' to sys.path
MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
