
import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent

from ddgs import DDGS


# ============================================================
# 1. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Live Web Agent 🤖",
    layout="centered"
)

st.title("🌐 The Live Internet Agent")
st.write(
    "Ask anything about current events. "
    "I will browse the web to find the answer. 🔍"
)


# ============================================================
# 2. SIDEBAR CONFIGURATION
# ============================================================

with st.sidebar:

    st.header("⚙️ System Config")

    user_api_key = st.text_input(
        "🔑 Groq API Key:",
        type="password"
    )

    use_search = st.toggle(
        "🌐 Enable Web Search",
        value=True
    )

    if use_search:
        st.info(
            "🛠️ Equipped with: Live Internet Search"
        )
    else:
        st.warning(
            "⚠️ Web search disabled. "
            "Agent will rely only on model knowledge."
        )


# ============================================================
# 3. MEMORY
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# 4. DISPLAY CHAT HISTORY
# ============================================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ============================================================
# 5. CUSTOM WEB SEARCH TOOL
# ============================================================

@tool
def web_search(query: str) -> str:
    """
    Search the live internet for current information.

    Use this tool whenever the user asks about:
    - current events
    - today's information
    - latest news
    - current prices
    - current gold prices
    - current stock prices
    - weather
    - recent developments
    - anything that may have changed recently
    """

    try:

        # ----------------------------------------------------
        # Explicitly select search engines.
        #
        # IMPORTANT:
        # Wikipedia is intentionally NOT included.
        # ----------------------------------------------------

        results = DDGS(timeout=15).text(
            query,
            region="in-en",
            safesearch="moderate",
            max_results=5,
            backend="bing"
        )

        if not results:
            return "No web results were found."

        # ----------------------------------------------------
        # Format search results for the LLM
        # ----------------------------------------------------

        formatted_results = []

        for i, result in enumerate(results, start=1):

            title = result.get("title", "")
            body = result.get("body", "")
            href = result.get("href", "")

            formatted_results.append(
                f"""
SOURCE {i}

Title:
{title}

URL:
{href}

Content:
{body}
"""
            )

        return "\n".join(formatted_results)

    except Exception as e:

        return (
            "Web search failed. "
            "Do not invent current information. "
            f"Search error: {str(e)}"
        )


# ============================================================
# 6. CHAT INPUT
# ============================================================

if user_query := st.chat_input(
    "💬 Ask about today's news..."
):

    if not user_api_key:

        st.error(
            "❌ Please add your Groq API key to continue."
        )

    else:

        # ----------------------------------------------------
        # Save user message
        # ----------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_query
            }
        )

        with st.chat_message("user"):
            st.markdown(user_query)


        # ====================================================
        # 7. INITIALIZE LLM
        # ====================================================

        llm = ChatGroq(
            temperature=0.2,
            model="openai/gpt-oss-20b",
            api_key=user_api_key
        )


        # ====================================================
        # 8. CONFIGURE TOOLS
        # ====================================================

        if use_search:

            active_tools = [
                web_search
            ]

            sys_prompt = """
You are a live internet research assistant.

IMPORTANT RULES:

1. You MUST use the web_search tool whenever the
   user asks about current, latest, today's, recent,
   live, or real-time information.

2. Never rely only on your internal knowledge for
   current information.

3. Carefully analyze the search results.

4. Do not invent facts, prices, dates, or numbers.

5. If the web search fails, clearly tell the user
   that live information could not be retrieved.

6. When answering current-price questions, clearly
   distinguish between:
   - search result information
   - your own calculations
   - information that could not be verified.

7. Give concise but useful answers.

You are a research agent, not a guessing agent.
"""

        else:

            active_tools = []

            sys_prompt = """
You are a helpful AI assistant.

Web search is disabled.

Answer using your available model knowledge.
Do not claim that information is live or verified
from the internet.
"""


        # ====================================================
        # 9. CREATE LANGGRAPH AGENT
        # ====================================================

        agent = create_react_agent(
            llm,
            tools=active_tools,
            prompt=sys_prompt
        )


        # ====================================================
        # 10. CONVERT STREAMLIT MEMORY
        # ====================================================

        langgraph_history = []

        for m in st.session_state.messages:

            if m["role"] == "user":

                langgraph_history.append(
                    HumanMessage(
                        content=m["content"]
                    )
                )

            elif m["role"] == "assistant":

                langgraph_history.append(
                    AIMessage(
                        content=m["content"]
                    )
                )


        # ====================================================
        # 11. EXECUTE AGENT
        # ====================================================

        with st.chat_message("assistant"):

            if use_search:
                spinner_msg = (
                    "🌐 Searching the live internet "
                    "and analyzing results..."
                )
            else:
                spinner_msg = "🧠 Thinking..."

            with st.spinner(spinner_msg):

                try:

                    result_state = agent.invoke(
                        {
                            "messages": langgraph_history
                        }
                    )

                    bot_answer = (
                        result_state["messages"][-1].content
                    )

                except Exception as e:

                    bot_answer = (
                        "❌ The agent encountered an error.\n\n"
                        f"Error: `{str(e)}`"
                    )


            # ------------------------------------------------
            # Display answer
            # ------------------------------------------------

            st.markdown(bot_answer)

            # ------------------------------------------------
            # Copyable answer
            # ------------------------------------------------

            st.code(
                bot_answer,
                language=None
            )


        # ====================================================
        # 12. SAVE ASSISTANT MESSAGE
        # ====================================================

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": bot_answer
            }
        )
