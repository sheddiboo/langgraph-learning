import os
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command

# Setup
load_dotenv()


# Define the state logic
class State(TypedDict):
    messages: Annotated[list, add_messages]


# Define tools
@tool
def get_stock_price(symbol: str) -> float:
    """Return the current price of a stock given the stock symbol."""
    return {
        "MSFT": 200.3,
        "AAPL": 100.4,
        "AMZN": 150.0,
        "RIL": 87.6
    }.get(symbol.upper(), 0.0)


@tool
def buy_stocks(symbol: str, quantity: int, total_price: float) -> str:
    """Buy stocks given the stock symbol and quantity."""

    # Human-in-the-loop logic
    # The code execution PAUSES here.
    # It sends the question to the user and waits for a 'resume' command.
    decision = interrupt(f"Approve buying {quantity} {symbol} stocks for ${total_price:.2f}?")

    if isinstance(decision, str) and decision.lower() == "yes":
        return f"Transaction Confirmed: You bought {quantity} shares of {symbol} for ${total_price:.2f}"
    else:
        return "Transaction Declined by user."


tools = [get_stock_price, buy_stocks]

# Graph definition
# Using Groq with Llama 3.3 (Fast and tool-capable)
# We set temperature=0 for deterministic tool usage
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


def chatbot_node(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


# Initialize Memory (Required for interrupts to work)
memory = MemorySaver()

builder = StateGraph(State)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

# Compile with checkpointer
graph = builder.compile(checkpointer=memory)


# Helper function
def print_clean(msg_content):
    """Helper to clean up output."""
    # Groq returns standard strings, but we keep the list check for robustness
    if isinstance(msg_content, list):
        clean_text = "".join([part["text"] for part in msg_content if "text" in part])
        print(f"Bot: {clean_text}\n")
    else:
        print(f"Bot: {msg_content}\n")


# Main execution
if __name__ == "__main__":
    # Unique thread ID to separate conversations
    config = {"configurable": {"thread_id": "groq_cli_demo"}}

    print("--- Asking for Information ---")
    query1 = "What is the current price of 10 MSFT stocks?"
    print(f"User: {query1}")

    state = graph.invoke(
        {"messages": [{"role": "user", "content": query1}]},
        config=config
    )
    print_clean(state["messages"][-1].content)

    print("--- Triggering the Purchase (Interrupt) ---")
    query2 = "Buy 10 MSFT stocks at current price."
    print(f"User: {query2}")

    # Run the graph. It will execute until it hits the 'interrupt' inside 'buy_stocks'
    state = graph.invoke(
        {"messages": [{"role": "user", "content": query2}]},
        config=config
    )

    # Check if we are paused
    if state.get("__interrupt__"):
        interrupt_info = state["__interrupt__"][0]
        print(f"\n[SYSTEM PAUSED] Approval Needed: {interrupt_info.value}")

        # Simulate User Input
        user_input = input("Do you approve this transaction? (yes/no): ")

        print("\n--- Resuming Execution ---")
        # Resume the graph by passing the user's decision back to the tool
        state = graph.invoke(Command(resume=user_input), config=config)

        print_clean(state["messages"][-1].content)