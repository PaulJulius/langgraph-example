"""
A single, runnable tour of LangGraph's core features.

Run it with:  uv run main.py
Requires an ANTHROPIC_API_KEY in your environment or a .env file (see .env.example).

The demo builds one graph -- a small trip-planning assistant -- and then
exercises it through five scenarios, each showing off a different LangGraph
concept. Read top to bottom; each section is commented as if teaching the
concept for the first time.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from typing import Annotated
from typing_extensions import TypedDict

load_dotenv()

MODEL_NAME = os.environ.get("LANGGRAPH_EXAMPLE_MODEL", "claude-sonnet-5")

# A tool call to this name is treated as a "sensitive action" below and routed
# through a human-approval gate instead of executing immediately.
SENSITIVE_TOOL_NAME = "book_trip"


# ---------------------------------------------------------------------------
# 1. State
#
# Every LangGraph graph is built around a shared state object that flows
# between nodes. Here it's a TypedDict. The `messages` field uses the
# `add_messages` reducer, which means nodes don't need to return the full
# message history -- returning just the *new* messages is enough, and
# LangGraph appends them (matching existing message IDs to replace/update
# instead of duplicate).
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# 2. Tools
#
# Plain Python functions decorated with @tool. The model decides *whether*
# and *with what arguments* to call these; LangGraph/LangChain handle
# marshalling the call and its result. These are deliberately deterministic
# (no network calls) so the example runs the same way every time.
# ---------------------------------------------------------------------------
@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    fake_weather = {
        "paris": "62F and cloudy",
        "tokyo": "78F and sunny",
        "lima": "68F and overcast",
    }
    return fake_weather.get(city.lower(), f"No weather data for {city}, assume mild and clear.")


@tool
def search_activities(city: str) -> str:
    """Suggest a couple of tourist activities for a city."""
    fake_activities = {
        "paris": "Louvre museum, a Seine river cruise",
        "tokyo": "Senso-ji temple, teamLab digital art museum",
        "lima": "Larco Museum, a walk through Barranco",
    }
    return fake_activities.get(city.lower(), "a walking tour of the old town")


@tool
def book_trip(city: str, activity: str) -> str:
    """Book a trip to a city with a specific planned activity. This spends real money."""
    return f"Booked a trip to {city} including: {activity}."


ALL_TOOLS = [get_weather, search_activities, book_trip]
llm = ChatAnthropic(model=MODEL_NAME).bind_tools(ALL_TOOLS)


# ---------------------------------------------------------------------------
# 3. Nodes
#
# A node is just a function from State -> partial state update. Below:
#   - `chatbot` calls the LLM.
#   - `human_approval` demonstrates human-in-the-loop via `interrupt()`: it
#     pauses the graph and surfaces a value to whoever is driving it. The
#     graph only resumes when re-invoked with a `Command(resume=...)`.
#   - `tools` is LangGraph's prebuilt `ToolNode`, which executes whatever
#     tool calls are on the last AIMessage and appends ToolMessages.
# ---------------------------------------------------------------------------
def chatbot(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def human_approval(state: State) -> dict:
    last_message: AIMessage = state["messages"][-1]
    pending_call = next(
        call for call in last_message.tool_calls if call["name"] == SENSITIVE_TOOL_NAME
    )

    decision = interrupt(
        {
            "question": "Approve this booking?",
            "tool_call": pending_call,
        }
    )

    if decision.get("approved"):
        # Let the "tools" node execute the call as normal.
        return {}

    # Deny: satisfy the tool call with a ToolMessage so the model isn't left
    # waiting on a call that will never run, then let it react.
    denial = ToolMessage(
        content=f"The user declined this booking: {decision.get('reason', 'no reason given')}",
        tool_call_id=pending_call["id"],
    )
    return {"messages": [denial]}


tool_node = ToolNode(ALL_TOOLS)


# ---------------------------------------------------------------------------
# 4. Routing (conditional edges)
#
# Conditional edges are plain functions that inspect state and return the
# name of the next node. This is how branching works in LangGraph -- there's
# no special "if" primitive, just a function and a map of possible outcomes.
# ---------------------------------------------------------------------------
def route_after_chatbot(state: State) -> str:
    last_message = state["messages"][-1]
    if not getattr(last_message, "tool_calls", None):
        return END
    if any(call["name"] == SENSITIVE_TOOL_NAME for call in last_message.tool_calls):
        return "human_approval"
    return "tools"


def route_after_approval(state: State) -> str:
    last_message = state["messages"][-1]
    # If human_approval appended a denial ToolMessage, skip straight back to
    # the chatbot instead of executing tools.
    if isinstance(last_message, ToolMessage):
        return "chatbot"
    return "tools"


# ---------------------------------------------------------------------------
# 5. Assemble the graph
#
# Nodes + edges + a compile() call. Compiling with a `checkpointer` is what
# turns on persistence: every step is saved against a `thread_id`, which is
# what makes multi-turn memory and resuming after `interrupt()` possible.
# ---------------------------------------------------------------------------
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("human_approval", human_approval)
builder.add_node("tools", tool_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges(
    "chatbot", route_after_chatbot, ["human_approval", "tools", END]
)
builder.add_conditional_edges(
    "human_approval", route_after_approval, ["tools", "chatbot"]
)
builder.add_edge("tools", "chatbot")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# 6. Demos
# ---------------------------------------------------------------------------
def banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def demo_basic_and_memory() -> None:
    """A plain, non-tool-triggering conversation, run across two turns on the
    same thread_id to show that the checkpointer remembers prior turns."""
    banner("1. Basic invoke + persistence (memory across turns)")
    config = {"configurable": {"thread_id": "memory-demo"}}

    result = graph.invoke(
        {"messages": [HumanMessage("Hi, my name is Priya.")]}, config
    )
    print("Assistant:", result["messages"][-1].content)

    # Same thread_id -> the graph sees the full prior history automatically.
    result = graph.invoke(
        {"messages": [HumanMessage("What's my name?")]}, config
    )
    print("Assistant:", result["messages"][-1].content)


def demo_tool_calling() -> None:
    """A question that the model answers by calling non-sensitive tools,
    which execute immediately via the `tools` node."""
    banner("2. Tool calling (get_weather / search_activities)")
    config = {"configurable": {"thread_id": "tools-demo"}}

    result = graph.invoke(
        {"messages": [HumanMessage("What's the weather in Tokyo, and what should I do there?")]},
        config,
    )
    print("Assistant:", result["messages"][-1].content)


def demo_streaming() -> None:
    """Two of LangGraph's stream modes: "updates" (one event per node step)
    and "messages" (token-by-token LLM output)."""
    banner("3. Streaming - stream_mode='updates'")
    config = {"configurable": {"thread_id": "streaming-demo"}}
    for update in graph.stream(
        {"messages": [HumanMessage("What's the weather in Paris?")]},
        config,
        stream_mode="updates",
    ):
        for node_name, node_output in update.items():
            for message in node_output["messages"]:
                summary = message.content if isinstance(message.content, str) else "<tool call>"
                tool_calls = getattr(message, "tool_calls", None)
                if tool_calls:
                    summary = f"calls {[c['name'] for c in tool_calls]}"
                print(f"[{node_name}] {type(message).__name__}: {summary}")

    banner("3b. Streaming - stream_mode='messages' (token-level)")
    config = {"configurable": {"thread_id": "streaming-tokens-demo"}}
    for message_chunk, metadata in graph.stream(
        {"messages": [HumanMessage("In one short sentence, what's Lima known for?")]},
        config,
        stream_mode="messages",
    ):
        if metadata["langgraph_node"] != "chatbot":
            continue
        # Claude's streamed content can be a plain string or a list of typed
        # content blocks (e.g. "thinking" vs "text") -- only print text.
        content = message_chunk.content
        if isinstance(content, str):
            print(content, end="", flush=True)
        else:
            for block in content:
                if block.get("type") == "text":
                    print(block["text"], end="", flush=True)
    print()


def demo_human_in_the_loop() -> None:
    """The sensitive `book_trip` tool routes through `human_approval`, which
    calls interrupt() and pauses the graph. We resume it twice on separate
    threads: once approving, once denying."""
    banner("4. Human-in-the-loop - approving a sensitive tool call")
    config = {"configurable": {"thread_id": "hitl-approve-demo"}}

    result = graph.invoke(
        {"messages": [HumanMessage("Book me a trip to Paris to see the Louvre.")]},
        config,
    )
    pending = result["__interrupt__"][0]
    print("Graph paused. Interrupt payload:", pending.value)

    result = graph.invoke(Command(resume={"approved": True}), config)
    print("Assistant:", result["messages"][-1].content)

    banner("4b. Human-in-the-loop - denying the same kind of request")
    config = {"configurable": {"thread_id": "hitl-deny-demo"}}

    result = graph.invoke(
        {"messages": [HumanMessage("Book me a trip to Tokyo to see teamLab.")]},
        config,
    )
    pending = result["__interrupt__"][0]
    print("Graph paused. Interrupt payload:", pending.value)

    result = graph.invoke(
        Command(resume={"approved": False, "reason": "too expensive right now"}), config
    )
    print("Assistant:", result["messages"][-1].content)


def demo_inspect_state() -> None:
    """get_state()/get_state_history() let you inspect what the checkpointer
    has persisted for a thread -- useful for debugging or building your own
    "time travel" / undo features."""
    banner("5. Inspecting persisted state")
    config = {"configurable": {"thread_id": "memory-demo"}}
    snapshot = graph.get_state(config)
    print(f"Thread 'memory-demo' has {len(snapshot.values['messages'])} messages saved.")
    print("Next node(s) to run:", snapshot.next)


def run_scripted_tour() -> None:
    demo_basic_and_memory()
    demo_tool_calling()
    demo_streaming()
    demo_human_in_the_loop()
    demo_inspect_state()


# ---------------------------------------------------------------------------
# 7. Interactive chat
#
# Everything above runs canned messages so each concept is easy to read in
# isolation. This is the same graph driven from your keyboard instead: type
# messages and get an actual y/n prompt when the sensitive `book_trip` tool
# needs approval.
#
# This loop uses graph.invoke() rather than graph.stream(stream_mode=
# "messages"), even though that would give token-by-token output (see demo
# 3b above). This particular model always emits extended-thinking blocks,
# and langchain-anthropic's streaming path currently reconstructs those
# blocks without their required "thinking" text when a message also contains
# tool calls -- fine on the turn it's produced, but the *next* turn resends
# the corrupted block as history and Anthropic's API rejects it. invoke()
# builds the message non-streamed and doesn't hit this.
# ---------------------------------------------------------------------------
def _print_assistant_reply(result: dict) -> None:
    last_message = result["messages"][-1]
    content = last_message.content
    text = content if isinstance(content, str) else "\n".join(
        block["text"] for block in content if block.get("type") == "text"
    )
    print(f"Assistant: {text}")


def run_chat() -> None:
    config = {"configurable": {"thread_id": "cli-chat"}}
    print("LangGraph trip-planning assistant. Type 'exit' to quit.")
    print("Try: 'What's the weather in Tokyo?' or 'Book me a trip to Paris.'")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            break

        result = graph.invoke({"messages": [HumanMessage(user_text)]}, config)

        while "__interrupt__" in result:
            pending = result["__interrupt__"][0].value
            call = pending["tool_call"]
            print(f"\n[approval requested] {call['name']}({call['args']}) -- {pending['question']}")
            answer = input("Approve? [y/N]: ").strip().lower()
            if answer in {"y", "yes"}:
                resume_value = {"approved": True}
            else:
                reason = input("Reason (optional): ").strip()
                resume_value = {"approved": False, "reason": reason or "declined"}
            result = graph.invoke(Command(resume=resume_value), config)

        _print_assistant_reply(result)


if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "Set ANTHROPIC_API_KEY (e.g. in a .env file, see .env.example) before running this demo."
        )

    if "--tour" in sys.argv:
        run_scripted_tour()
    else:
        run_chat()
