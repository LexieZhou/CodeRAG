"""
Response models for system output.

Contains:
- RerankResult: Reranked and scored retrieval results
- SufficiencyCheck: Evaluation of information adequacy
- FinalResponse: Formatted answer to user
- IterationState: State tracking for iterative retrieval
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum

from .retrieval import CodeSnippet


class SufficiencyStatus(str, Enum):
    """Status of information sufficiency."""
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"


class RerankResult(BaseModel):
    """Reranked and scored retrieval results."""
    ranked_snippets: List[CodeSnippet] = Field(
        default_factory=list, 
        description="Snippets ordered by relevance"
    )
    rerank_scores: List[float] = Field(
        default_factory=list,
        description="Reranking scores for each snippet"
    )
    top_k: int = Field(10, description="Number of top results to keep")


class SufficiencyCheck(BaseModel):
    """Evaluation of information adequacy."""
    status: SufficiencyStatus = Field(..., description="Sufficiency status")
    confidence: int = Field(..., ge=1, le=5, description="Confidence score (1-5): 1=little useful info, 2=some useful info, 3=moderate info, 4=most info provided, 5=complete info")
    provided_info: List[str] = Field(default_factory=list, description="What information was found")
    missing_info: List[str] = Field(default_factory=list, description="What information is still needed")
    explanation: str = Field(..., description="Explanation of the assessment")
    should_iterate: bool = Field(..., description="Whether to continue iterating")


class FinalResponse(BaseModel):
    """Formatted answer to user query."""
    answer: str = Field(..., description="The final answer to the user")
    supporting_code: List[CodeSnippet] = Field(
        default_factory=list,
        description="Code snippets supporting the answer"
    )
    confidence_score: int = Field(..., ge=1, le=5, description="Confidence score (1-5): 1=little useful info, 2=some useful info, 3=moderate info, 4=most info provided, 5=complete info")
    total_iterations: int = Field(1, description="Number of iterations performed")
    sources_used: List[str] = Field(
        default_factory=list,
        description="File paths of sources used"
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IterationState(BaseModel):
    """State tracking for iterative retrieval."""
    iteration_number: int = Field(1, description="Current iteration")
    max_iterations: int = Field(3, description="Maximum allowed iterations")
    current_top_k_snippets: List[CodeSnippet] = Field(
        default_factory=list,
        description="Current top-K snippets after reranking (updated each iteration)"
    )
    query_history: List[str] = Field(
        default_factory=list,
        description="History of queries used"
    )
    sufficiency_history: List[SufficiencyCheck] = Field(
        default_factory=list,
        description="History of sufficiency checks"
    )
    should_continue: bool = Field(True, description="Whether to continue iterating")
    predicted_code: Optional[str] = Field(None, description="Predicted code from previous iteration (for code completion tasks)")
    
    # Detailed iteration tracking
    iteration_details: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Detailed information for each iteration"
    )