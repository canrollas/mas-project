"""
Sample examples from the existing dataset
and save them for reproducible evaluation.
"""

import json
import random
from datasets import load_dataset

OUTPUT_FILE = "sampled_examples.json"
N_SAMPLES = 5
SEED = 42


def main():
    random.seed(SEED)

    # Dataset is already in the project cache
    dataset = load_dataset("demelin/moral_stories", split="train")

    indices = random.sample(range(len(dataset)), N_SAMPLES)

    examples = []
    for i, idx in enumerate(indices, start=1):
        row = dataset[idx]
        examples.append({
            "id": i,
            "dataset_idx": idx,
            "situation": row["situation"],
            "norm": row["norm"],
            "intention": row["intention"],
            "moral_action": row["moral_action"],
            "immoral_action": row["immoral_action"],
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)

    print(f"✅ Saved {N_SAMPLES} sampled examples to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
