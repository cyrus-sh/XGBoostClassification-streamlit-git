"""
Helper script to run training from project root
"""
import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.training.train import train_model

if __name__ == "__main__":
    train_model()

