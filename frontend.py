import streamlit as st
from ai_researcher2 import INITIAL_PROMPT, graph, config
from pathlib import Path
import logging
from langchain_core.messages import AIMessage

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Basic app config
st.set_page_config(page_title="Research AI Agent", page_icon="📄")
st.title("📄 Research AI Agent")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    logger.info("Initialized chat history")

if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None

# Chat interface
user_input = st.chat_input("What research topic would you like to explore?")

if user_input:
    # Log and display user input
    logger.info(f"User input: {user_input}")
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    # Prepare input for the agent
    chat_input = {"messages": [{"role": "system", "content": INITIAL_PROMPT}] + st.session_state.chat_history}
    logger.info("Starting agent processing...")

    # Stream agent response
    full_response = ""
    for s in graph.stream(chat_input, config, stream_mode="values"):
        message = s["messages"][-1]

        # --- Handle tool calls ---
        if getattr(message, "tool_calls", None):
            for tool_call in message.tool_calls:
                logger.info(f"Tool call: {tool_call['name']}")

                # Handle arxiv_search results
                if tool_call["name"] == "arxiv_search" and "output" in tool_call:
                    papers = tool_call["output"].get("entries", [])
                    if papers:
                        with st.chat_message("assistant"):
                            st.markdown("### 🔍 Recent Papers Found")
                            for paper in papers:
                                st.markdown(
                                    f"**{paper['title']}**  \n"
                                    f"👨‍🔬 Authors: {', '.join(paper['authors'])}  \n"
                                    f"📄 [PDF Link]({paper['pdf']})  \n"
                                    f"🗂 Categories: {', '.join(paper['categories'])}  \n\n"
                                    f"{paper['summary'][:500]}..."
                                )

                # Handle render_latex_pdf result
                if tool_call["name"] == "render_latex_pdf" and "output" in tool_call:
                    pdf_path = tool_call["output"]
                    st.session_state.pdf_path = pdf_path
                    with st.chat_message("assistant"):
                        st.success(f"📄 Research paper generated! [Download PDF]({pdf_path})")

        # --- Handle assistant response (normal text) ---
        if isinstance(message, AIMessage) and message.content:
            text_content = message.content if isinstance(message.content, str) else str(message.content)
            full_response += text_content + " "
            st.chat_message("assistant").write(full_response)

    # Add final response to history
    if full_response:
        st.session_state.chat_history.append({"role": "assistant", "content": full_response})

# Show previously generated PDF (if exists)
if st.session_state.pdf_path:
    st.sidebar.markdown("### 📄 Generated Research Paper")
    st.sidebar.download_button(
        label="Download Last Generated PDF",
        file_name=Path(st.session_state.pdf_path).name,
        mime="application/pdf",
        data=open(st.session_state.pdf_path, "rb").read()
    )
