# gsm8k

GSM8K evaluator for grade-school math word problems.

## Overview
- **Environment ID**: `gsm8k`
- **Dataset**: [gsm8k](https://huggingface.co/datasets/gsm8k)
- **Split sizes**: train=7,473, test=1,319
- **Task**: Single-turn math reasoning

## Usage
```bash
uv run vf-eval gsm8k -a '{"split": "test"}'
```

## Files
- `gsm8k.py`: Environment implementation
- `pyproject.toml`: Dependencies
- `README.md`: This file
