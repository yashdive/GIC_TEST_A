# Building Type Classifier Pipeline

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional extras:

```bash
pip install -e ".[gpu]"
pip install -e ".[test]"
pip install -e ".[dev]"
```

## Running the Pipeline

```bash
python run_pipeline.py \
	--data ./src/data/tiny_gsv_dataset \
	--output ./outputs 
```

**Output files:**
- `outputs/intermediate_results.jsonl` (per-image records)
- `outputs/predictions.csv` (per-location predictions)
