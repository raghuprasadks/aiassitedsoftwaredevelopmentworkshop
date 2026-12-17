"""Simple calculator agent built with LangChain and Cohere.

Install dependencies with:
    pip install langchain langchain-cohere python-dotenv

Set COHERE_API_KEY in a local .env file.
"""

import ast
import math
import operator
import os
from typing import Callable

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_cohere import ChatCohere
from langchain.tools import tool


MAX_EXPRESSION_LENGTH = 200
MAX_INTEGER_BITS = 4096
MAX_EXPONENT = 1000

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _evaluate(node.operand)
        value = _UNARY_OPERATORS[type(node.op)](operand)
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXPONENT):
            raise ValueError(f"Exponent must be between -{MAX_EXPONENT} and {MAX_EXPONENT}")
        value = _BINARY_OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError("Only numbers and basic arithmetic operations are supported")

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("Result must be a real number")
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise ValueError(f"Integer result exceeds {MAX_INTEGER_BITS} bits")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Result must be finite")
    return value


@tool
def calculate(expression: str) -> str:
    """Safely calculate a basic arithmetic expression using +, -, *, /, //, %, or **."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    parsed = ast.parse(expression, mode="eval")
    return str(_evaluate(parsed.body))


def main() -> None:
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        raise ValueError("COHERE_API_KEY is missing. Add it to a .env file.")

    agent = create_agent(
        model=ChatCohere(model="command-a-03-2025"),
        tools=[calculate],
        system_prompt=(
            "You are a simple math calculator assistant. Use the calculate tool "
            "for arithmetic questions and explain the result clearly."
        ),
    )

    print("Simple Math Calculator Agent")
    print("Enter a calculation or question. Type 'exit' or 'quit' to stop.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        response = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]}
        )
        print("Agent:", response["messages"][-1].content)


if __name__ == "__main__":
    main()