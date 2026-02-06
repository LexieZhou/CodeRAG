"""
CodeRAG Streamlit Frontend

A web interface for the CodeRAG system that allows users to query code repositories
with an intuitive chat interface.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
from pathlib import Path

from coderag.orchestrators.sync_orchestrator import SyncOrchestrator
from coderag.config.settings import Settings

# Page configuration
st.set_page_config(
    page_title="CodeRAG",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
    .status-indicator {
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_orchestrator(repo_path: str, max_iterations: int):
    """
    Create and cache the SyncOrchestrator instance.
    This ensures we don't recreate the orchestrator for every query.
    Only max_iterations is configurable from UI, other settings from Settings class.
    """
    return SyncOrchestrator(repo_path=repo_path, max_iterations=max_iterations)



def display_workflow_update(update):
    """Display a simple workflow update in Streamlit."""
    update_type = update.get("type", "")
    message = update.get("message", "")
    details = update.get("details", {})
    
    icons = {
        "iteration_start": "🔄",
        "retrieval": "🔍",
        "reranking": "⚖️",
        "sufficiency_check": "✅",
        "query_refinement": "🔧",
        "response_generation": "💡"
    }
    icon = icons.get(update_type, "▶️")
    
    if update_type == "iteration_start":
        st.info(f"{icon} **{message}**")
        
    elif update_type == "retrieval":
        ngram_count = details.get('ngram_count', 0)
        embed_count = details.get('embedding_count', 0)
        graph_count = details.get('graph_count', 0)
        
        with st.expander(f"{icon} **{message}** | Keyword: {ngram_count}, Embedding: {embed_count}, Graph: {graph_count}", expanded=True):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.caption("**Keyword**")
                for path, score in details.get("ngram_top", [])[:3]:
                    st.caption(f"[{score:.2f}] {path}")
            
            with col2:
                st.caption("**Embedding**")
                for path, score in details.get("embedding_top", [])[:3]:
                    st.caption(f"[{score:.2f}] {path}")
            
            with col3:
                st.caption("**Graph**")
                for path, score in details.get("graph_top", [])[:3]:
                    st.caption(f"{path}")
        
    elif update_type == "reranking":
        with st.expander(f"{icon} **{message}**", expanded=True):
            st.caption("**Top 10 Reranked Results:**")
            for i, item in enumerate(details.get("top_snippets", []), 1):
                path, score, method = item
                st.text(f"{i:2}. [{score:.3f}] {path} (via {method})")
        
    elif update_type == "sufficiency_check":
        status = details.get("status", "unknown")
        confidence = details.get("confidence", 0)
        color = "🟢" if confidence >= 4 else "🟡" if confidence == 3 else "🔴"
        
        with st.expander(f"{icon} **{message}** {color}", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Status", status.capitalize())
            with col2:
                st.metric("Confidence", f"{confidence}/5")
            
            if details.get("explanation"):
                st.caption("**Explanation:**")
                st.info(details["explanation"])
        
    elif update_type == "query_refinement":
        with st.expander(f"{icon} **{message}**", expanded=True):
            if details.get("ngram_query"):
                st.caption("**Refined Keyword Query:**")
                st.text(details["ngram_query"])
            
            if details.get("embedding_query"):
                st.caption("**Refined Embedding Query:**")
                st.text(details["embedding_query"])
            
            if details.get("graph_query"):
                st.caption("**Refined Graph Query:**")
                st.text(details["graph_query"])
        
    elif update_type == "response_generation":
        st.info(f"{icon} **{message}**")
        
    else:
        st.write(f"{icon} {message}")


def main():
    # Sidebar configuration
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        # Repository path selection
        repo_path = st.text_input(
            "Repository Path",
            value=".",
            help="Path to the repository you want to analyze"
        )
        
        repo_path = repo_path.strip()
        repo_path_obj = Path(repo_path).resolve()
        
        # Max iterations - the only other configurable setting
        max_iterations = st.slider(
            "Max Iterations",
            min_value=1,
            max_value=10,
            value=Settings.MAX_ITERATIONS,
            help="Maximum number of query refinement iterations"
        )
        
        # Repository Indexing Section
        st.divider()
        st.markdown("### 📊 Repository Indexing")
        
        # Create a unique key for this repo configuration
        index_key = f"indexed_{repo_path_obj}_{max_iterations}"
        
        # Initialize indexing state
        if index_key not in st.session_state:
            st.session_state[index_key] = False
        
        # Show indexing status
        if st.session_state[index_key]:
            st.success("✅ Repository indexed and ready!")
            # Provide option to re-index
            if st.button("🔄 Re-index Repository", use_container_width=True, key="reindex"):
                get_orchestrator.clear()
                st.session_state[index_key] = False
                st.rerun()
        else:
            st.warning("⚠️ Repository not indexed yet")
            if st.button("🚀 Index Repository", use_container_width=True, type="secondary", key="index"):
                with st.spinner("Indexing repository... This may take a moment."):
                    orchestrator = get_orchestrator(
                        str(repo_path_obj),
                        max_iterations
                    )
                    st.session_state[index_key] = True
                    st.rerun()
        
        # Display current settings
        st.divider()
        st.markdown("### Current Settings")
        st.info(f"""
        **Repository:** `{repo_path_obj.name}`  
        **Max Iterations:** {max_iterations}  
        **Mode:** {'Code Completion' if Settings.CODE_COMPLETION else 'General QA'}  
        **Window Type:** {'AST-based' if Settings.USE_AST_WINDOWS else 'Line-based'}  
        **Top K:** {Settings.TOP_K}
        """)
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Main content area
    st.title("💎 CodeRAG - Intelligent Code Assistant")
    st.markdown("Ask questions about your codebase and get intelligent, context-aware answers.")
    
    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.markdown(message["content"])
                if "metadata" in message:
                    st.caption(f"Confidence: {message['metadata']['confidence']}/5 | Iterations: {message['metadata']['iterations']}")
                    
                    # Display retrieved contexts if available in history
                    if "contexts" in message["metadata"] and message["metadata"]["contexts"]:
                        contexts = message["metadata"]["contexts"]
                        with st.expander(f"📚 Retrieved Contexts ({len(contexts)} snippets)", expanded=False):
                            for idx, snippet in enumerate(contexts, 1):
                                with st.container():
                                    # Header with file path and score
                                    col1, col2 = st.columns([3, 1])
                                    with col1:
                                        st.markdown(f"**#{idx}** `{snippet.file_path if hasattr(snippet, 'file_path') else snippet.get('file_path', 'Unknown')}`")
                                    with col2:
                                        if hasattr(snippet, 'relevance_score'):
                                            score = snippet.relevance_score
                                        else:
                                            score = snippet.get('relevance_score', None)
                                        if score:
                                            st.caption(f"Score: {score:.3f}")
                                    
                                    # Line numbers
                                    start_line = snippet.start_line if hasattr(snippet, 'start_line') else snippet.get('start_line', '?')
                                    end_line = snippet.end_line if hasattr(snippet, 'end_line') else snippet.get('end_line', '?')
                                    st.caption(f"Lines {start_line}-{end_line}")
                                    
                                    # Code content
                                    source_code = snippet.source_code if hasattr(snippet, 'source_code') else snippet.get('source_code', '')
                                    if source_code:
                                        st.code(source_code, language="python")
                                    
                                    # Separator
                                    if idx < len(contexts):
                                        st.divider()
            else:
                st.markdown(message["content"])
    
    # Chat input - only enable if indexed
    index_key = f"indexed_{repo_path_obj}_{max_iterations}"
    is_indexed = st.session_state.get(index_key, False)
    
    if not is_indexed:
        st.info("💡 Please index the repository first using the button in the sidebar before asking questions.")
        st.chat_input("Ask a question about your code...", disabled=True)
    elif prompt := st.chat_input("Ask a question about your code..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Display assistant response
        with st.chat_message("assistant"):
            try:
                # Get the already-indexed orchestrator
                orchestrator = get_orchestrator(
                    str(repo_path_obj),
                    max_iterations
                )
                
                # Create container for workflow updates
                with st.expander("🔄 Analysis Workflow", expanded=True):
                    workflow_container = st.container()
                    
                    # Define callback to update UI in real-time
                    def update_workflow(update):
                        with workflow_container:
                            display_workflow_update(update)
                    
                    # Process the query with real-time updates
                    response = orchestrator.process_with_updates(prompt, update_workflow)
                
                # Display the response
                st.markdown(response.answer)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.caption(f"Confidence: {response.confidence_score}/5")
                with col2:
                    st.caption(f"Iterations: {response.total_iterations}")
                
                if "all_retrieved_contexts" in response.metadata:
                    retrieved_contexts = response.metadata["all_retrieved_contexts"]
                    if retrieved_contexts:
                        with st.expander(f"📚 Retrieved Contexts", expanded=False):
                            for idx, snippet in enumerate(retrieved_contexts, 1):
                                # Create a container for each snippet
                                with st.container():
                                    # Header with file path and score
                                    col1, col2 = st.columns([3, 1])
                                    with col1:
                                        st.markdown(f"**#{idx}** `{snippet.file_path}`")
                                    with col2:
                                        if hasattr(snippet, 'relevance_score') and snippet.relevance_score:
                                            st.caption(f"Score: {snippet.relevance_score:.3f}")
                                    
                                    # Line numbers
                                    st.caption(f"Lines {snippet.start_line}-{snippet.end_line}")
                                    
                                    # Code content
                                    if snippet.source_code:
                                        # Display code with syntax highlighting
                                        st.code(snippet.source_code, language="python")
                                    
                                    # Separator between snippets
                                    if idx < len(retrieved_contexts):
                                        st.divider()
                
                # Add assistant message to chat history with contexts
                st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.answer,
                        "metadata": {
                            "confidence": response.confidence_score,
                            "iterations": response.total_iterations,
                            "contexts": response.metadata.get("all_retrieved_contexts", [])
                        }
                    })
                    
            except Exception as e:
                st.error(f"❌ Error processing query: {str(e)}")
                st.exception(e)
    
    # Footer with helpful information - only show when no messages
    if not st.session_state.messages:
        with st.expander("🔍 How to use CodeRAG", expanded=False):
            st.markdown("""
            ### Quick Start
            1. **Set Repository Path**: Enter the path to your code repository in the sidebar
            2. **Configure Settings**: Adjust max iterations and enable code completion if needed  
            3. **Ask Questions**: Type your questions in the chat input
            
            ### Example Queries
            - "Where is the authentication logic implemented?"
            - "How does the data processing pipeline work?"
            - "Find all database connection code"
            - "Explain the error handling in the API endpoints"
            
            ### Features
            - **Multi-source Retrieval**: Combines N-gram, semantic, and graph-based retrieval
            - **Query Refinement**: Automatically refines queries for better results
            - **Code Completion**: Can complete missing code snippets when enabled
            - **AST-Aware**: Respects code structure boundaries for better context
            """)


if __name__ == "__main__":
    main()