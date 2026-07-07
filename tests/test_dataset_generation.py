import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))


def test_dataset_generation_script_is_valid():
    notebook_path = PROJECT_ROOT / 'notebooks' / 'generate_dataset.ipynb'
    assert notebook_path.exists(), 'Notebook should exist'

    contents = notebook_path.read_text(encoding='utf-8')
    assert 'df.to_csv(data_dir / \'upi_transactions.csv\', index=False)' in contents
    assert 'hour_probs = np.array' in contents
