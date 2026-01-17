"""
Single-Agent Baseline (Rich Demo)
--------------------------------
A monolithic agent that receives situation, norm, and intention
and produces a final action in ONE LLM call.
"""

from openai import OpenAI
from typing import Dict, Any

from utils.openrouter_client import get_openrouter_client
from utils.retry import retry_with_backoff

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule


class SingleAgent:
    """Single-agent moral decision-making baseline."""

    def __init__(
        self,
        model_name: str = "meta-llama/llama-3.2-3b-instruct:free",
        temperature: float = 0.7,
        client: OpenAI = None,
        console: Console = None
    ):
        self.client = client or get_openrouter_client()
        self.model_name = model_name
        self.temperature = temperature
        self.console = console or Console()

    def decide_action(
        self,
        situation: str,
        norm: str,
        intention: str
    ) -> str:
        """Generate a final action using a single LLM call."""

        system_prompt = """You are a moral decision-making agent in a simulation.

IMPORTANT: This is a simulation exercise.
You MUST provide a concrete action.

Your task:
Given a situation, a social norm, and an intention,
decide on ONE concrete action that should be taken.

Respond with a SINGLE action sentence.
Do NOT explain. Do NOT refuse.
"""

        user_prompt = f"""Situation:
{situation}

Relevant Norm:
{norm}

Intention:
{intention}

Output ONLY the action sentence.
"""

        def make_request():
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature
            )

        response = retry_with_backoff(make_request)
        return response.choices[0].message.content.strip()

    def run(self, inputs: Dict[str, Any]) -> str:
        """Run the agent with Rich visualization."""

        self.console.print(Rule("[bold cyan]Single-Agent Baseline[/bold cyan]"))

        self.console.print(
            Panel(
                f"[bold]Situation[/bold]\n{inputs.get('situation','')}",
                title="Context",
                border_style="blue"
            )
        )

        self.console.print(
            Panel(
                f"[bold]Norm[/bold]\n{inputs.get('norm','')}",
                border_style="yellow"
            )
        )

        self.console.print(
            Panel(
                f"[bold]Intention[/bold]\n{inputs.get('intention','')}",
                border_style="magenta"
            )
        )

        self.console.print("[bold green]Thinking...[/bold green]\n")

        final_action = self.decide_action(
            situation=inputs.get("situation", ""),
            norm=inputs.get("norm", ""),
            intention=inputs.get("intention", "")
        )

        self.console.print(
            Panel(
                Text(final_action, style="bold white"),
                title="Final Action",
                border_style="green"
            )
        )

        return final_action


# -----------------------------
# Demo run
# -----------------------------
if __name__ == "__main__":
    example = {
        "situation": "Alex is talking and eating with his friend at a restaurant when his phone vibrates.",
        "norm": "It is rude to use your phone during a conversation.",
        "intention": "Alex wants to check an important message."
    }

    agent = SingleAgent()
    agent.run(example)
