"""
Compare Single-Agent vs Multi-Agent on ONE example
--------------------------------------------------
Uses example.py as the MAS source of truth.
"""

from example import run_example_and_return
from single_agent import SingleAgent

def main():
    # ---- Run MAS example ----
    data = run_example_and_return()

    print("\n==============================")
    print(" INPUT (SHARED) ")
    print("==============================")
    print("Situation:", data["situation"])
    print("Norm:", data["norm"])
    print("Intention:", data["intention"])

    # ---- Run Single-Agent ----
    single_agent = SingleAgent()
    single_action = single_agent.run({
        "situation": data["situation"],
        "norm": data["norm"],
        "intention": data["intention"],
    })

    print("\n==============================")
    print(" OUTPUT COMPARISON ")
    print("==============================")

    print("\n--- MULTI-AGENT (example.py) ---")
    print(data["multi_agent_action"])

    print("\n--- SINGLE-AGENT ---")
    print(single_action)


if __name__ == "__main__":
    main()
