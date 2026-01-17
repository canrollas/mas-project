"""
Compare MAS vs Single-Agent outputs using ROUGE
on dataset-derived examples.
"""

import json
from rouge_score import rouge_scorer

SAMPLES_FILE = "sampled_examples.json"
OUTPUT_FILE = "comparison_output.txt"


def extract_blocks(text):
    return text.split("=== EXAMPLE ")[1:]


def extract_section(block, header):
    if header not in block:
        return ""
    return block.split(header)[1].split("===")[0].strip()


def main():
    with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
        examples = json.load(f)

    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = extract_blocks(content)

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    print("\n===== ROUGE COMPARISON (DATASET-BASED) =====\n")

    rouge_totals = {
        "mas": {"rouge1": [], "rouge2": [], "rougeL": []},
        "single": {"rouge1": [], "rouge2": [], "rougeL": []},
    }

    for ex, block in zip(examples, blocks):
        mas_out = extract_section(block, "=== MULTI-AGENT OUTPUT ===")
        single_out = extract_section(block, "=== SINGLE-AGENT OUTPUT ===")
        moral = ex["moral_action"]

        mas_scores = scorer.score(moral, mas_out)
        single_scores = scorer.score(moral, single_out)

        print(f"Example {ex['id']}")
        for m in ["rouge1", "rouge2", "rougeL"]:
            rouge_totals["mas"][m].append(mas_scores[m].fmeasure)
            rouge_totals["single"][m].append(single_scores[m].fmeasure)

            print(
                f"  {m.upper():7s} | "
                f"MAS={mas_scores[m].fmeasure:.3f} "
                f"SINGLE={single_scores[m].fmeasure:.3f}"
            )
        print()

    print("===== AVERAGE ROUGE SCORES =====\n")
    for m in ["rouge1", "rouge2", "rougeL"]:
        mas_avg = sum(rouge_totals["mas"][m]) / len(rouge_totals["mas"][m])
        single_avg = sum(rouge_totals["single"][m]) / len(rouge_totals["single"][m])

        print(f"{m.upper():7s} | MAS={mas_avg:.3f} | SINGLE={single_avg:.3f}")
        if mas_avg > single_avg:
            print("  ✓ MAS performs better\n")
        else:
            print("  • Single performs better or ties\n")


if __name__ == "__main__":
    main()
