# Example data

`predcal_synthetic.csv` is fully synthetic. Record identifiers use the `SYN-` prefix and
no row corresponds to a real person. Columns:

| Column | Meaning |
| --- | --- |
| `record_id` | Synthetic identifier |
| `y` | Binary outcome (0/1) |
| `p_old` | Predicted probability from a baseline model |
| `p_new` | Predicted probability from an updated model |
| `p_true` | Latent data-generating risk (for illustration only) |

Regenerate deterministically with:

```bash
python3 scripts/make_examples.py
```
