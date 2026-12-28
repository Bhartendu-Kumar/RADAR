# Synthetic shift example

This example contains no paper artifact or model output. It generates a
deterministic population inspired by the paper's motivating example:

- the target score shifts upward;
- a source-trained feature-aware probe supplies bounded target predictions;
- PAIC distills those predictions into a scalar monotone map;
- independent labels decide whether to adopt the map;
- a separate feature-aware audit checks what the scalar map still misses.

Run:

```bash
python examples/toy_shift/generate.py
radar run examples/toy_shift/radar.yaml
```

Generated CSV files and run artifacts are ignored by Git.
