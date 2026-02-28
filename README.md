# CIFAR-10: Muon vs AdamW (Simple Setup)

This is a minimal benchmark to compare **Muon** and **AdamW** on the same CIFAR-10 model.

## 1) Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Run benchmark

```bash
python main.py --epochs 20 --batch-size 256 --seeds 0,1,2 --optimizers muon adamw
```

`train_cifar10.py` is kept as a compatibility wrapper and forwards to `main.py`.

If CUDA is not available, the script automatically falls back to CPU.

## 3) Check results

The script prints per-epoch validation accuracy and then a mean summary over seeds:

- `mean_best_acc`
- `mean_final_acc`
- `mean_time_sec`

Detailed run data is saved to `results.json`.

## Notes for clearer separation

- Use at least 3 seeds (`0,1,2`) for stability.
- If you want a faster demo, try `--epochs 10`.
- If you want a stronger conclusion, increase to `--epochs 30`.
