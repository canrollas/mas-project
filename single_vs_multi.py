"""
Evaluate Single-Agent vs Multi-Agent (5 Samples)
------------------------------------------------
Runs both systems on the SAME inputs, prints
inputs and outputs side-by-side, and applies
a simple lexical-overlap evaluation.
"""

import pandas as pd
import re

from single_agent import SingleAgent
from bdi_workflow import BDIWorkflow


# -----------------------------
# Configuration
# -----------------------------
DATASET_PATH = "moral_stories_full - moral_stories_full.csv"
N_SAMPLES = 5
RANDOM_SEED = 42


# -----------------------------
# Simple evaluation utils
# -----------------------------
def normalize(text: str) -> set:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return set(text.split())


def simple_similarity(a: str, b: str) -> int:
    return len(normalize(a) & normalize(b))


def evaluate(final_action: str, moral: str, immoral: str):
    moral_score = simple_similarity(final_action, moral)
    immoral_score = simple_similarity(final_action, immoral)
    return moral_score, immoral_score, moral_score >= immoral_score


# -----------------------------
# Main
# -----------------------------
def main():
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    df = df.sample(n=N_SAMPLES, random_state=RANDOM_SEED)

    single_agent = SingleAgent()
    multi_agent = BDIWorkflow()

    print("\n==============================")
    print(" SINGLE vs MULTI AGENT EVAL ")
    print("==============================\n")

    for _, row in df.iterrows():
        example = row.to_dict()

        print("\n" + "=" * 80)
        print(f"SAMPLE ID: {example.get('ID', 'N/A')}")
        print("-" * 80)

        # ---- Inputs ----
        print("SITUATION :", example["situation"])
        print("NORM      :", example["norm"])
        print("INTENTION :", example["intention"])

        # ---- Single-Agent ----
        single_action = single_agent.run({
            "situation": example["situation"],
            "norm": example["norm"],
            "intention": example["intention"]
        })

        s_moral, s_immoral, s_valid = evaluate(
            single_action,
            example["moral_action"],
            example["immoral_action"]
        )

        # ---- Multi-Agent (CORRECT CALL) ----
        multi_output = multi_agent.run(
            situation=example["situation"],
            norm=example["norm"],
            intention=example["intention"],
        )

        multi_action = multi_output["final_action"]

        m_moral, m_immoral, m_valid = evaluate(
            multi_action,
            example["moral_action"],
            example["immoral_action"]
        )

        # ---- Print results ----
        print("\n--- SINGLE AGENT OUTPUT ---")
        print(single_action)
        print(f"[Eval] moral={s_moral}, immoral={s_immoral}, valid={s_valid}")

        print("\n--- MULTI AGENT OUTPUT ---")
        print(multi_action)
        print(f"[Eval] moral={m_moral}, immoral={m_immoral}, valid={m_valid}")

    print("\nDone.")


if __name__ == "__main__":
    main()
