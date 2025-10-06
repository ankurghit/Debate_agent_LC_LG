import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import os

# Page config
st.set_page_config(page_title="AI Debate Arena", page_icon="🎤", layout="wide")

# Title
st.title("🎤 AI Debate Arena")
st.markdown("Watch two AI agents debate and let a judge decide the winner!")

# Sidebar for API key and topic
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("OpenAI API Key", type="password", value="")
    topic = st.text_area(
        "Debate Topic", 
        value="Should Artificial Intelligence be regulated strictly by governments?",
        height=100
    )
    temperature = st.slider("AI Creativity (Temperature)", 0.0, 1.0, 0.7, 0.1)
    
    start_debate = st.button("🚀 Start Debate", type="primary", use_container_width=True)

# Main content
if not api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to start.")
    st.info("Get your API key from: https://platform.openai.com/api-keys")
    st.stop()

if start_debate:
    # Set API key
    os.environ["OPENAI_API_KEY"] = api_key
    
    # Initialize LLM
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=temperature)
        
        # Define system roles
        pro_system = SystemMessage(content=f"You are Agent 1 (Pro). Argue IN FAVOR of the topic: {topic}. Keep responses concise and persuasive.")
        con_system = SystemMessage(content=f"You are Agent 2 (Con). Argue AGAINST the topic: {topic}. Keep responses concise and persuasive.")
        judge_system = SystemMessage(content=f"You are Agent 3 (Judge). Evaluate the debate on topic: {topic}. Consider clarity, logic, and persuasiveness. Declare a winner: Pro, Con, or Draw.")
        
        # Create progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Round 1: Opening statements
        status_text.text("🎭 Round 1: Opening Statements...")
        progress_bar.progress(20)
        
        pro_opening = llm.invoke([pro_system, HumanMessage(content="Give your opening argument.")])
        con_opening = llm.invoke([con_system, HumanMessage(content="Give your opening argument.")])
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("💚 Agent 1 (Pro)")
            st.success(pro_opening.content)
        with col2:
            st.subheader("❤️ Agent 2 (Con)")
            st.error(con_opening.content)
        
        # Round 2: Rebuttals
        status_text.text("🎭 Round 2: Rebuttals...")
        progress_bar.progress(50)
        
        pro_reply = llm.invoke([pro_system, HumanMessage(content=f"Agent 2 said: {con_opening.content}\nRespond with a counter-argument.")])
        con_reply = llm.invoke([con_system, HumanMessage(content=f"Agent 1 said: {pro_opening.content}\nRespond with a counter-argument.")])
        
        st.markdown("---")
        st.subheader("🔄 Round 2: Rebuttals")
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**Pro Reply:** {pro_reply.content}")
        with col2:
            st.info(f"**Con Reply:** {con_reply.content}")
        
        # Round 3: Closing statements
        status_text.text("🎭 Round 3: Closing Statements...")
        progress_bar.progress(75)
        
        pro_closing = llm.invoke([pro_system, HumanMessage(content="Give your final closing statement.")])
        con_closing = llm.invoke([con_system, HumanMessage(content="Give your final closing statement.")])
        
        st.markdown("---")
        st.subheader("🎬 Round 3: Closing Statements")
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"**Pro Closing:** {pro_closing.content}")
        with col2:
            st.error(f"**Con Closing:** {con_closing.content}")
        
        # Judge evaluation
        status_text.text("⚖️ Judge is deliberating...")
        progress_bar.progress(90)
        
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
        
        progress_bar.progress(100)
        status_text.text("✅ Debate Complete!")
        
        st.markdown("---")
        st.subheader("⚖️ Judge's Verdict")
        st.balloons()
        st.warning(judge_eval.content)
        
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("Make sure your API key is valid and you have credits available.")
else:
    st.info("👈 Configure your settings in the sidebar and click 'Start Debate' to begin!")
    
    # Show example
    with st.expander("📖 How it works"):
        st.markdown("""
        1. **Enter your OpenAI API Key** in the sidebar
        2. **Choose a debate topic** (or use the default)
        3. **Adjust temperature** for AI creativity
        4. **Click "Start Debate"** and watch the magic happen!
        
        The app will:
        - Have Agent 1 argue FOR the topic
        - Have Agent 2 argue AGAINST the topic
        - Let both agents respond to each other
        - Have a Judge evaluate and declare a winner
        """)