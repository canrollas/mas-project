"""
Run Single-Agent baseline on the SAME sampled dataset
and append outputs to comparison_output.txt
"""

import json
from single_agent import SingleAgent

SAMPLES_FILE = "sampled_examples.json"
OUTPUT_FILE = "comparison_output.txt"


def main():
    with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
        examples = json.load(f)

    agent = SingleAgent()

    for ex in examples:
        print(f"[Single] Running example {ex['id']} (dataset idx={ex['dataset_idx']})")

        single_action = agent.run({
            "situation": ex["situation"],
            "norm": ex["norm"],
            "intention": ex["intention"],
        })

        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write("\n=== SINGLE-AGENT OUTPUT ===\n")
            f.write(single_action + "\n")

    print("✅ Single-Agent results appended to comparison_output.txt")


if __name__ == "__main__":
    main()
