"""
Query models for user input and query refinement.

Contains:
- UserQuery: Initial user input
- RefinedQuery: Enhanced query for subsequent iterations
- QueryContext: Additional context for retrieval
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime

from .retrieval import CodeSnippet


class UserQuery(BaseModel):
    """Initial user query input."""
    query: str = Field(..., description="The user's natural language query")
    context: Optional[str] = Field(None, description="Additional context provided by user")
    timestamp: datetime = Field(default_factory=datetime.now)
    session_id: Optional[str] = Field(None, description="Session identifier for tracking")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata like lineno for code completion")

class RefinedQueryOnly(BaseModel):
    """Refined query without previous snippets."""
    ngram_refined_query: str = Field(..., description="Refined query for NGram agent")
    embedding_refined_query: str = Field(..., description="Refined query for embedding agent")
    graph_refined_query: str = Field(..., description="Refined query for graph-based retrieval")

class RefinedQuery(BaseModel):
    """Enhanced query for subsequent iterations."""
    original_query: str = Field(..., description="Original user query")
    iteration_count: int = Field(1, description="Current iteration number (starts at 1)")
    previous_snippets: List["CodeSnippet"] = Field(default_factory=list, description="Code snippets from previous iterations")
    ngram_refined_query: str = Field(..., description="Refined query for NGram agent")
    embedding_refined_query: str = Field(..., description="Refined query for embedding agent")
    graph_refined_query: str = Field(..., description="Refined query for graph-based retrieval")

class QueryIntent(BaseModel):
    """Simple analyzed intent for focused code search."""
    analysis: str = Field(..., description="Brief understanding of what user wants")
    text_queries: List[str] = Field(..., description="List of clear text queries for searching code")