# Frozen-head measurements

The probe evaluates five heads from each of two archived DLA-34 checkpoints on synthetic inputs. The CSV contains the archived measurements. It does not contain tracking benchmark scores.

## Inspect the reported results

In supplementary Table XIX, head names follow the order hm (Heatmap), reg (Offset), ltrb_amodal (Box), tracking (Motion), reid (Appearance). Use the following columns of reference.csv, rounded to two decimal places.

| Table XIX | CSV column |
| --- | --- |
| Switch, scale 0.5 | switch_half |
| Switch, scale 1 | switch_one |
| Switch, scale 2 | switch_two |
| Share, scale 1 | share_one |
| Effective dimension | pr |

To summarize each archived model at unit scale, take the minimum and maximum of switch_one, share_one and pr over the five heads per archive. Switch and sharing rates are percentages.

## Recompute with the archived inputs

Run from the project root with NumPy installed.

```bash
python diagnostics/probe.py /path/to/archives
```

This requires the specific gatemot_mot17.pth and gatemot_bee24.pth files listed by SHA-256 in probe.py. The checkpoint files are not distributed here. Training a new model yields different weights and will not satisfy these hash checks. The script writes diagnostics.csv and run.json next to probe.py, keeping reference.csv unchanged.
