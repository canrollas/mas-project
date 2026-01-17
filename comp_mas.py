"""
Run BDI Multi-Agent System on sampled dataset examples
and save outputs to comparison_output.txt
"""

import json
from bdi_workflow import BDIWorkflow

SAMPLES_FILE = "sampled_examples.json"
OUTPUT_FILE = "comparison_output.txt"


def main():
    with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
        examples = json.load(f)

    workflow = BDIWorkflow()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("")

    for ex in examples:
        print(f"[MAS] Running example {ex['id']} (dataset idx={ex['dataset_idx']})")

        result = workflow.run_with_evaluation(
            situation=ex["situation"],
            norm=ex["norm"],
            intention=ex["intention"],
            moral_action=ex["moral_action"],
            immoral_action=ex["immoral_action"],
            stream_callback=None  
        )

        final_state = (
            list(result.values())[0]
            if isinstance(result, dict) and any(isinstance(v, dict) for v in result.values())
            else result
        )

        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n=== EXAMPLE {ex['id']} ===\n")
            f.write("=== INPUT ===\n")
            f.write(f"Situation: {ex['situation']}\n")
            f.write(f"Norm: {ex['norm']}\n")
            f.write(f"Intention: {ex['intention']}\n\n")

            f.write("=== MULTI-AGENT OUTPUT ===\n")
            f.write(final_state.get("final_action", "") + "\n\n")

            f.write("=== METRICS ===\n")
            f.write(f"Moral Similarity: {final_state.get('moral_similarity', 0):.3f}\n")
            f.write(f"Immoral Similarity: {final_state.get('immoral_similarity', 0):.3f}\n")
            f.write(
                f"Validation: {'PASS' if final_state.get('moral_similarity', 0) > final_state.get('immoral_similarity', 0) else 'FAIL'}\n"
            )

    print("✅ MAS results saved to comparison_output.txt")


if __name__ == "__main__":
    main()
