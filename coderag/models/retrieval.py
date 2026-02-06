"""
Retrieval result models.

Contains:
- RetrievalResult: Base result from any retrieval agent
- NGramResult: Results from n-gram matching
- EmbeddingResult: Results from semantic search
- GraphResult: Results from graph queries
- CombinedResults: Merged results from all agents
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class RetrievalStrategy(str, Enum):
    """Types of retrieval strategies."""
    NGRAM = "ngram"
    EMBEDDING = "embedding"
    GRAPH = "graph"


class CodeSnippet(BaseModel):
    """A retrieved code snippet."""
    qualified_name: Optional[str] = Field(None, description="Qualified name for graph-based retrieval")
    source_code: str = Field(..., description="The actual code content")
    file_path: str = Field(..., description="Path to the source file")
    start_line: int = Field(..., description="Starting line number")
    end_line: int = Field(..., description="Ending line number")
    language: str = Field(..., description="Programming language")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="Relevance score [0,1]")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    docstring: str | None = None
    found: bool = True
    error_message: str | None = None
    retrieval_strategy: Optional[RetrievalStrategy] = Field(None, description="Strategy that retrieved this snippet")


class RetrievalResult(BaseModel):
    """Base result from any retrieval agent."""
    strategy: RetrievalStrategy = Field(..., description="Which strategy produced this result")
    snippets: List[CodeSnippet] = Field(default_factory=list, description="Retrieved code snippets")
    query_used: str = Field(..., description="The exact query used for retrieval")
    metadata: Dict[str, Any] = Field(default_factory=dict)



class CombinedResults(BaseModel):
    """Merged results from all retrieval agents."""
    ngram_results: List[CodeSnippet] = None
    embedding_results: List[CodeSnippet] = None
    graph_results: List[CodeSnippet] = None
    total_snippets: int = Field(0, description="Total unique snippets across all strategies")
    query_id: str = Field(..., description="Unique identifier for this query")
    iteration: int = Field(1, description="Current iteration number")