# agent_debate_langgraph_with_tools.py - Multi-Agent Debate System with Tool Calling
"""
Installation Requirements:
pip install langchain-openai langchain-core langgraph
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated, Sequence, Literal
import operator
import os

# Set your OpenAI API key
os.environ["OPENAI_API_KEY"] = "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"

# Define the debate topic
TOPIC = "Should Artificial Intelligence be regulated strictly by governments?"

# Initialize the LLM with tool calling capability
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# ========== DEFINE TOOLS ==========

@tool
def search_facts(query: str) -> str:
    """Search for facts and statistics to support debate arguments.
    
    Args:
        query: The search query for finding relevant facts
    
    Returns:
        Relevant facts and statistics
    """
    # Simulated fact database - in production, connect to real API
    facts_db = {
        "ai regulation": "According to a 2024 survey, 72% of AI researchers support some form of government regulation. The EU AI Act was passed in 2024.",
        "ai safety": "AI safety incidents increased 340% from 2021-2023 according to AIAAIC database.",
        "innovation": "Countries with lighter tech regulation saw 45% higher startup formation rates (2020-2023).",
        "privacy": "Data breaches involving AI systems affected 2.3 billion records in 2023.",
        "economy": "AI is projected to contribute $15.7 trillion to global economy by 2030.",
        "jobs": "AI could automate 30% of work hours by 2030, affecting 400-800 million jobs globally."
    }
    
    # Simple keyword matching
    for key, value in facts_db.items():
        if key.lower() in query.lower():
            return f"📊 Fact Retrieved: {value}"
    
    return f"📊 No specific facts found for '{query}', but general AI trends show rapid growth and increasing concerns."

@tool
def analyze_argument_strength(argument: str) -> str:
    """Analyze the logical strength and identify potential weaknesses in an argument.
    
    Args:
        argument: The argument text to analyze
    
    Returns:
        Analysis of argument strength and weaknesses
    """
    # Simple heuristic analysis
    word_count = len(argument.split())
    has_evidence = any(word in argument.lower() for word in ["study", "research", "data", "statistics", "according"])
    has_examples = any(word in argument.lower() for word in ["example", "instance", "case", "such as"])
    
    strength = "Strong" if (word_count > 50 and has_evidence) else "Moderate" if word_count > 30 else "Weak"
    
    analysis = f"""
🔍 Argument Analysis:
- Strength: {strength}
- Length: {word_count} words
- Contains Evidence: {'Yes' if has_evidence else 'No'}
- Contains Examples: {'Yes' if has_examples else 'No'}
- Recommendation: {'Add more concrete examples and data' if not has_evidence else 'Strong factual backing'}
"""
    return analysis

@tool
def get_historical_precedent(topic: str) -> str:
    """Get historical precedents related to regulation topics.
    
    Args:
        topic: The regulation topic to search for precedents
    
    Returns:
        Historical precedents and their outcomes
    """
    precedents = {
        "technology regulation": "Historical precedent: FDA regulation of pharmaceuticals (1906) initially resisted but led to safer products and increased public trust.",
        "innovation": "Historical precedent: Aviation regulation (1920s) - strict safety rules didn't hinder innovation; commercial flight grew 100x.",
        "privacy": "Historical precedent: GDPR (2018) - feared to hurt tech companies, but EU tech sector grew 23% post-implementation.",
    }
    
    for key, value in precedents.items():
        if key in topic.lower():
            return f"📜 {value}"
    
    return "📜 Historical precedents suggest balanced regulation often supports long-term growth."

# Bind tools to LLM
tools = [search_facts, analyze_argument_strength, get_historical_precedent]
llm_with_tools = llm.bind_tools(tools)

# ========== STATE DEFINITION ==========

class DebateState(TypedDict):
    messages: Annotated[Sequence[dict], operator.add]
    topic: str
    round: int
    pro_opening: str
    con_opening: str
    pro_reply: str
    con_reply: str
    pro_closing: str
    con_closing: str
    judge_verdict: str
    tool_calls: list

# ========== AGENT FUNCTIONS WITH TOOL CALLING ==========

def pro_agent_opening(state: DebateState) -> DebateState:
    """Agent 1 (Pro) - Opening Statement with Tool Access"""
    print("\n🟢 Agent 1 (Pro) - Opening Statement...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 1 (Pro). Argue IN FAVOR of the topic: {state['topic']}. "
                f"You have access to tools to search facts, analyze arguments, and find historical precedents. "
                f"Use these tools to strengthen your arguments. Keep responses concise and persuasive."
    )
    
    response = llm_with_tools.invoke([
        system_msg,
        HumanMessage(content="Give your opening argument. Use tools if needed to gather supporting facts.")
    ])
    
    # Check if tool calls were made
    if response.tool_calls:
        print(f"  🔧 Tools called: {len(response.tool_calls)}")
        return {
            "messages": [{"role": "pro_opening", "content": response.content, "tool_calls": response.tool_calls}],
            "pro_opening": response.content or "Processing tool calls...",
            "tool_calls": response.tool_calls,
            "round": state.get("round", 0) + 1
        }
    
    print(f"\n🟢 Pro Opening:\n{response.content}\n")
    
    return {
        "messages": [{"role": "pro_opening", "content": response.content}],
        "pro_opening": response.content,
        "tool_calls": [],
        "round": state.get("round", 0) + 1
    }

def con_agent_opening(state: DebateState) -> DebateState:
    """Agent 2 (Con) - Opening Statement with Tool Access"""
    print("🔴 Agent 2 (Con) - Opening Statement...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 2 (Con). Argue AGAINST the topic: {state['topic']}. "
                f"You have access to tools to search facts, analyze arguments, and find historical precedents. "
                f"Use these tools to strengthen your arguments. Keep responses concise and persuasive."
    )
    
    response = llm_with_tools.invoke([
        system_msg,
        HumanMessage(content="Give your opening argument. Use tools if needed to gather supporting facts.")
    ])
    
    if response.tool_calls:
        print(f"  🔧 Tools called: {len(response.tool_calls)}")
        return {
            "messages": [{"role": "con_opening", "content": response.content, "tool_calls": response.tool_calls}],
            "con_opening": response.content or "Processing tool calls...",
            "tool_calls": response.tool_calls
        }
    
    print(f"\n🔴 Con Opening:\n{response.content}\n")
    
    return {
        "messages": [{"role": "con_opening", "content": response.content}],
        "con_opening": response.content,
        "tool_calls": []
    }

def pro_agent_reply(state: DebateState) -> DebateState:
    """Agent 1 (Pro) - Counter-Argument with Tools"""
    print("🟢 Agent 1 (Pro) - Counter-Argument...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 1 (Pro). Argue IN FAVOR of the topic: {state['topic']}. "
                f"You have access to tools. Use them to strengthen your counter-argument."
    )
    
    response = llm_with_tools.invoke([
        system_msg,
        HumanMessage(
            content=f"Agent 2 said: {state['con_opening']}\n\n"
                   f"Respond with a counter-argument. Use analyze_argument_strength to find weaknesses in their argument."
        )
    ])
    
    if response.tool_calls:
        print(f"  🔧 Tools called: {len(response.tool_calls)}")
        return {
            "messages": [{"role": "pro_reply", "content": response.content, "tool_calls": response.tool_calls}],
            "pro_reply": response.content or "Processing tool calls...",
            "tool_calls": response.tool_calls,
            "round": state.get("round", 0) + 1
        }
    
    print(f"\n🟢 Pro Reply:\n{response.content}\n")
    
    return {
        "messages": [{"role": "pro_reply", "content": response.content}],
        "pro_reply": response.content,
        "tool_calls": [],
        "round": state.get("round", 0) + 1
    }

def con_agent_reply(state: DebateState) -> DebateState:
    """Agent 2 (Con) - Counter-Argument with Tools"""
    print("🔴 Agent 2 (Con) - Counter-Argument...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 2 (Con). Argue AGAINST the topic: {state['topic']}. "
                f"You have access to tools. Use them to strengthen your counter-argument."
    )
    
    response = llm_with_tools.invoke([
        system_msg,
        HumanMessage(
            content=f"Agent 1 said: {state['pro_opening']}\n\n"
                   f"Respond with a counter-argument. Use tools to find supporting evidence."
        )
    ])
    
    if response.tool_calls:
        print(f"  🔧 Tools called: {len(response.tool_calls)}")
        return {
            "messages": [{"role": "con_reply", "content": response.content, "tool_calls": response.tool_calls}],
            "con_reply": response.content or "Processing tool calls...",
            "tool_calls": response.tool_calls
        }
    
    print(f"\n🔴 Con Reply:\n{response.content}\n")
    
    return {
        "messages": [{"role": "con_reply", "content": response.content}],
        "con_reply": response.content,
        "tool_calls": []
    }

def pro_agent_closing(state: DebateState) -> DebateState:
    """Agent 1 (Pro) - Closing Statement"""
    print("🟢 Agent 1 (Pro) - Closing Statement...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 1 (Pro). Give your final closing statement for: {state['topic']}"
    )
    
    response = llm.invoke([
        system_msg,
        HumanMessage(content="Give your final closing statement.")
    ])
    
    print(f"\n🟢 Pro Closing:\n{response.content}\n")
    
    return {
        "messages": [{"role": "pro_closing", "content": response.content}],
        "pro_closing": response.content,
        "round": state.get("round", 0) + 1
    }

def con_agent_closing(state: DebateState) -> DebateState:
    """Agent 2 (Con) - Closing Statement"""
    print("🔴 Agent 2 (Con) - Closing Statement...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 2 (Con). Give your final closing statement for: {state['topic']}"
    )
    
    response = llm.invoke([
        system_msg,
        HumanMessage(content="Give your final closing statement.")
    ])
    
    print(f"\n🔴 Con Closing:\n{response.content}\n")
    
    return {
        "messages": [{"role": "con_closing", "content": response.content}],
        "con_closing": response.content
    }

def judge_agent(state: DebateState) -> DebateState:
    """Agent 3 (Judge) - Final Evaluation"""
    print("⚖️  Judge - Evaluating Debate...")
    
    system_msg = SystemMessage(
        content=f"You are Agent 3 (Judge). Evaluate the debate on topic: {state['topic']}. "
                f"Consider clarity, logic, use of evidence/tools, and persuasiveness. "
                f"Declare a winner: Pro, Con, or Draw."
    )
    
    debate_transcript = f"""
Debate Transcript:

ROUND 1 - Opening Statements:
Agent 1 (Pro): {state['pro_opening']}

Agent 2 (Con): {state['con_opening']}

ROUND 2 - Counter-Arguments:
Agent 1 Reply: {state['pro_reply']}

Agent 2 Reply: {state['con_reply']}

ROUND 3 - Closing Statements:
Agent 1 Closing: {state['pro_closing']}

Agent 2 Closing: {state['con_closing']}

Evaluate based on:
1. Clarity and coherence
2. Logical strength and evidence (including tool usage)
3. Persuasiveness
4. How well each addressed opponent's points

Declare: Pro wins, Con wins, or Draw (with reasoning).
"""
    
    response = llm.invoke([
        system_msg,
        HumanMessage(content=debate_transcript)
    ])
    
    print(f"\n⚖️  Judge Verdict:\n{response.content}\n")
    
    return {
        "messages": [{"role": "judge", "content": response.content}],
        "judge_verdict": response.content
    }

def should_continue(state: DebateState) -> Literal["tools", "continue"]:
    """Determine if we should call tools or continue to next agent"""
    if state.get("tool_calls"):
        return "tools"
    return "continue"

# ========== BUILD LANGGRAPH WORKFLOW ==========

def create_debate_graph():
    """Create the debate workflow graph with tool calling"""
    workflow = StateGraph(DebateState)
    
    # Add agent nodes
    workflow.add_node("pro_opening", pro_agent_opening)
    workflow.add_node("con_opening", con_agent_opening)
    workflow.add_node("pro_reply", pro_agent_reply)
    workflow.add_node("con_reply", con_agent_reply)
    workflow.add_node("pro_closing", pro_agent_closing)
    workflow.add_node("con_closing", con_agent_closing)
    workflow.add_node("judge", judge_agent)
    
    # Add tool node
    workflow.add_node("tools", ToolNode(tools))
    
    # Define the debate flow
    workflow.set_entry_point("pro_opening")
    workflow.add_edge("pro_opening", "con_opening")
    workflow.add_edge("con_opening", "pro_reply")
    workflow.add_edge("pro_reply", "con_reply")
    workflow.add_edge("con_reply", "pro_closing")
    workflow.add_edge("pro_closing", "con_closing")
    workflow.add_edge("con_closing", "judge")
    workflow.add_edge("judge", END)
    
    # Tool calling edges (if needed in future enhancement)
    workflow.add_edge("tools", "con_opening")  # After tools, continue flow
    
    return workflow.compile()

# ========== MAIN EXECUTION ==========

if __name__ == "__main__":
    print("="*80)
    print(f"🎯 Debate Topic: {TOPIC}")
    print(f"🔧 Tools Available: {[tool.name for tool in tools]}")
    print("="*80)
    
    # Create the debate graph
    debate_graph = create_debate_graph()
    
    # Initialize state
    initial_state = {
        "messages": [],
        "topic": TOPIC,
        "round": 0,
        "pro_opening": "",
        "con_opening": "",
        "pro_reply": "",
        "con_reply": "",
        "pro_closing": "",
        "con_closing": "",
        "judge_verdict": "",
        "tool_calls": []
    }
    
    # Run the debate
    print("\n📢 STARTING DEBATE WITH TOOL CALLING...\n")
    final_state = debate_graph.invoke(initial_state)
    
    print("="*80)
    print("🏁 Debate Complete!")
    print("="*80)
    
    # Print summary
    print("\n📋 DEBATE SUMMARY:")
    print(f"\nTotal Rounds: {final_state.get('round', 0)}")
    print(f"\nFinal Verdict Preview: {final_state['judge_verdict'][:200]}...")