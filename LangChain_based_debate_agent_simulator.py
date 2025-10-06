# agent_open_Ai.py - UPDATED IMPORTS
from langchain_openai import ChatOpenAI  # OpenAI models are in langchain-openai
from langchain_community.llms import HuggingFacePipeline  # Community models
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

import os
os.environ["OPENAI_API_KEY"] = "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"

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

topic = "Should Artificial Intelligence be regulated strictly by governments?"

# Define system roles
pro_system = SystemMessage(content=f"You are Agent 1 (Pro). Argue IN FAVOR of the topic: {topic}. Keep responses concise and persuasive.")
con_system = SystemMessage(content=f"You are Agent 2 (Con). Argue AGAINST the topic: {topic}. Keep responses concise and persuasive.")
judge_system = SystemMessage(content=f"You are Agent 3 (Judge). Evaluate the debate on topic: {topic}. Consider clarity, logic, and persuasiveness. Declare a winner: Pro, Con, or Draw.")

# Initial debate statements
pro_opening = llm.invoke([pro_system, HumanMessage(content="Give your opening argument.")])
con_opening = llm.invoke([con_system, HumanMessage(content="Give your opening argument.")])

print("Agent 1 (Pro):", pro_opening.content)
print("Agent 2 (Con):", con_opening.content)

# Round 2
pro_reply = llm.invoke([pro_system, HumanMessage(content=f"Agent 2 said: {con_opening.content}\nRespond with a counter-argument.")])
con_reply = llm.invoke([con_system, HumanMessage(content=f"Agent 1 said: {pro_opening.content}\nRespond with a counter-argument.")])

print("\nAgent 1 (Pro Reply):", pro_reply.content)
print("Agent 2 (Con Reply):", con_reply.content)

# Round 3 (closing statements)
pro_closing = llm.invoke([pro_system, HumanMessage(content="Give your final closing statement.")])
con_closing = llm.invoke([con_system, HumanMessage(content="Give your final closing statement.")])

print("\nAgent 1 (Pro Closing):", pro_closing.content)
print("Agent 2 (Con Closing):", con_closing.content)

# Judge evaluates
judge_eval = llm.invoke([
    judge_system,
    HumanMessage(content=f"""
Debate Transcript:
Agent 1 (Pro): {pro_opening.content}
Agent 2 (Con): {con_opening.content}
Agent 1 Reply: {pro_reply.content}
Agent 2 Reply: {con_reply.content}
Agent 1 Closing: {pro_closing.content}
Agent 2 Closing: {con_closing.content}

Now declare the winner with reasoning.
""")
])

print("\n⚖️ Judge Verdict:", judge_eval.content)