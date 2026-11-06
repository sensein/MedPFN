"""Small end-to-end API example with programmatically generated toy inputs.

The short step count is for trying the interface, not a quality recommendation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from medpfn import MedPFNGenerator, SamplerConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("synthetic.csv"))
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    data = pd.DataFrame(
        {
            "measurement": rng.normal(size=48),
            "group": np.resize(["a", "b", "c"], 48),
            "outcome": np.resize(["negative", "positive"], 48),
        }
    )
    config = SamplerConfig(steps=8, batch_size=16)
    with MedPFNGenerator(
        config=config, device=args.device, checkpoint=args.checkpoint
    ) as generator:
        generator.fit(data, target="outcome")
        synthetic = generator.sample(16, class_balance="balanced")
    # Use an exclusive file handle so running the example twice cannot overwrite input.
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        synthetic.to_csv(stream, index=False)
    print(f"Saved synthetic rows to {args.output}")


if __name__ == "__main__":
    main()
