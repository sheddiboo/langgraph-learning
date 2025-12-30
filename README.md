# LangGraph Learning & Demos 🦜🕸️

A comprehensive collection of examples demonstrating how to build stateful, agentic AI workflows using **LangGraph**, **LangChain**, and **Groq (Llama 3.3)**.

This repository progresses from basic graph structures to advanced patterns like persistent memory, tool calling, and **Human-in-the-Loop (HITL)** approval workflows.

![Project Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange)

## 📂 Project Structure

| File | Description |
| :--- | :--- |
| **`main.py`** | **Flagship Demo:** A CLI-based agent that uses tools, persistent memory, and pauses execution for human approval (HITL) before sensitive actions (like "buying" stocks). |
| `simple_graph.ipynb` | Introduction to LangGraph nodes, edges, and basic state management. |
| `graph_with_condition.ipynb`| Demonstrates conditional edges (routing logic) where the graph makes decisions based on LLM output. |
| `tool_call.ipynb` | How to bind custom Python functions (tools) to an LLM. |
| `tool_call_agent.ipynb` | Building a complete ReAct-style agent that can reason and use tools autonomously. |
| `memory.ipynb` | Implementation of `MemorySaver` to enable conversation history and context retention across sessions. |
| `langsmith_tracing.ipynb` | Setting up LangSmith to trace, debug, and monitor agent steps in real-time. |
| `.env` | Configuration file for API keys (Not committed to Git). |

## ✨ Key Features Demonstrated

* **Stateful Graphs:** Managing conversation context across multiple turns.
* **Tool Usage:** Connecting LLMs to external data (mock stock prices) and actions.
* **Conditional Logic:** Dynamic routing based on user input or model decisions.
* **Human-in-the-Loop (HITL):** Using `interrupt` and `Command` to pause the agent and wait for user confirmation before executing critical tools.
* **Checkpointing:** Saving the graph state to resume conversations later.

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/langgraph-learning.git](https://github.com/your-username/langgraph-learning.git)
cd langgraph-learning