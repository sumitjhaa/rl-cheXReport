"""v2: the small-model RL study, split into small modules.

    STAGE=checks python -m v2.entry     # assertions only, no data, no GPU
    STAGE=canary MAX_STUDIES=64 python -m v2.entry
    STAGE=sft python -m v2.entry       # supervised baseline
    STAGE=rft python -m v2.entry       # rejection-sampling baseline
    STAGE=rl ALGO=dapo REWARD=setdist+chexbert+radgraph python -m v2.entry
    STAGE=seeds python -m v2.entry     # mean and s.d. over every result file in OUT_DIR

Layout: `config` holds the knobs, `rewards` the terms and their mixing, `algos` the advantage rules and the
loss shape, `drivers` the three training loops, `evals` the metrics and the seed table, `checks` the
assertions. `smallrl.py` (the tested library) supplies data, the frozen encoder, the writer and the scorers.
"""

__all__ = ["config", "rewards", "algos", "drivers", "evals", "checks"]
