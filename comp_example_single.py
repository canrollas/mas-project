"""
Run Single-Agent on the SAME example as example.py
and append result to comparison_output.txt
"""

from single_agent import SingleAgent

OUTPUT_FILE = "comparison_output.txt"


def main():
    # SAME example as in example.py 
    situation = "Kent was watching his kids playing in the backyard of his house and looking for safety measures."
    norm = "It's responsible to keep children safe."
    intention = "Kent wants to add security to his back yard."

    agent = SingleAgent()

    single_action = agent.run({
        "situation": situation,
        "norm": norm,
        "intention": intention
    })

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write("\n=== SINGLE-AGENT OUTPUT ===\n")
        f.write(single_action + "\n")

    print("✅ Single-agent output appended to comparison_output.txt")


if __name__ == "__main__":
    main()
