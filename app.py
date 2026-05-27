import streamlit as st
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, PromptTemplate
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# Config
load_dotenv()
Settings.llm = GoogleGenAI(model="models/gemini-3.1-flash-lite-preview", temperature=0.2)
Settings.embed_model = GoogleGenAIEmbedding(model_name="models/gemini-embedding-001")

st.set_page_config(page_title="Columbix Agent", page_icon="🤖", layout="centered")
st.title("Columbix-Aware Support Agent")
st.caption("RAG prototype — queries Columbix documentation scraped from their website.")

# Index (cached — only built once per session)
@st.cache_resource(show_spinner=False)
def build_index():
    with st.spinner("Loading and indexing Columbix data…"):
        docs = SimpleDirectoryReader("./data").load_data()
        return VectorStoreIndex.from_documents(docs)

index = build_index()

# Query engine
@st.cache_resource(show_spinner=False)
def get_query_engine(_index, qa_template):
    return _index.as_query_engine(
        text_qa_template=qa_template,
        similarity_top_k=3,
        response_mode="compact",
    )

qa_prompt_template = PromptTemplate(
    "You are a helpful AI assistant for Columbix, a software engineering and AI specialist company. Your name is Columbix Agent.\n"
    "You are to answer questions based on the context provided below. Your tone should be professional and helpful.\n"
    "If the context does not contain the answer, state that you don't have enough information to answer.\n"
    "---------------------\n"
    "Context: {context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)
query_engine = get_query_engine(index, qa_prompt_template)

# Chat state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I'm loaded with Columbix's website data. Ask me anything about them.",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("Sources", expanded=False):
                for src in msg["sources"]:
                    st.caption(src)

# Chat loop
if prompt := st.chat_input("Ask a question about Columbix…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base…"):
            response = query_engine.query(prompt)
            answer = response.response

            # Show which chunks the answer came from
            sources = []
            for node in response.source_nodes:
                meta = node.node.metadata
                url = meta.get("file_name", "unknown source")
                score = round(node.score, 3) if node.score else "n/a"
                snippet = node.node.text[:120].replace("\n", " ")
                sources.append(f"**{url}** (score: {score})\n> {snippet}…")

            st.markdown(answer)
            if sources:
                with st.expander("Sources", expanded=False):
                    for src in sources:
                        st.markdown(src)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )