"""
Pydantic models for LLM service requests and responses.

All LLM services use these models for type-safe serialization/deserialization.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# Query Analyzer Models
class QueryAnalyzerRequest(BaseModel):
    """Request for query analyzer LLM service."""
    user_query: str = Field(..., description="User's original query")
    start_prompt: str = Field(..., description="Start prompt template")
    system_prompt: str = Field(..., description="System prompt for the LLM")


class QueryAnalyzerResponse(BaseModel):
    """Response from query analyzer LLM service."""
    analysis: str = Field(..., description="Analysis of the user query")
    text_queries: List[str] = Field(..., description="Generated text queries for code search")


# Cypher Generator Models
class CypherGeneratorRequest(BaseModel):
    """Request for Cypher generator LLM service."""
    user_analysis: str = Field(..., description="Analysis from query analyzer")
    text_queries: List[str] = Field(..., description="Text queries for search")
    cypher_prompt_template: str = Field(..., description="Cypher prompt template")
    system_prompt: str = Field(..., description="System prompt for Cypher generation")


class CypherGeneratorResponse(BaseModel):
    """Response from Cypher generator LLM service."""
    cypher_queries: List[str] = Field(..., description="Generated Cypher queries")
    explanation: str = Field(default="", description="Explanation of the queries")


# Sufficiency Evaluator Models
class SufficiencyEvaluatorRequest(BaseModel):
    """Request for sufficiency evaluator LLM service."""
    query_text: str = Field(..., description="Query text")
    snippets_summary: str = Field(..., description="Summary of retrieved code snippets")
    num_snippets: int = Field(..., description="Number of snippets")
    avg_score: float = Field(..., description="Average relevance score")
    max_score: float = Field(..., description="Maximum relevance score")
    iteration: int = Field(..., description="Current iteration number")
    max_iterations: int = Field(..., description="Maximum iterations allowed")


class SufficiencyEvaluatorResponse(BaseModel):
    """Response from sufficiency evaluator LLM service."""
    status: str = Field(..., description="Status: 'sufficient' or 'insufficient'")
    confidence: int = Field(..., description="Confidence score 1-5")
    provided_info: List[str] = Field(..., description="Information that was provided")
    missing_info: List[str] = Field(..., description="Information that is missing")
    explanation: str = Field(..., description="Explanation of the assessment")
    should_iterate: bool = Field(..., description="Whether to continue iterating")


# Query Refinement Models
class QueryRefinementRequest(BaseModel):
    """Request for query refinement LLM service."""
    original_query: str = Field(..., description="Original user query")
    provided_info: List[str] = Field(..., description="Information already found")
    missing_info: List[str] = Field(..., description="Information still missing")
    predicted_code: Optional[str] = Field(None, description="Predicted code from previous iteration")
    code_completion: bool = Field(False, description="Whether this is code completion task")


class QueryRefinementResponse(BaseModel):
    """Response from query refinement LLM service."""
    ngram_refined_query: str = Field(..., description="Refined query for NGram search")
    embedding_refined_query: str = Field(..., description="Refined query for embedding search")
    graph_refined_query: str = Field(..., description="Refined query for graph search")


# Response Generator Models
class ResponseGeneratorRequest(BaseModel):
    """Request for response generator LLM service."""
    query: str = Field(..., description="User query")
    snippets: List[dict] = Field(..., description="Retrieved code snippets")
    missing_info: List[str] = Field(..., description="Missing information")
    code_completion: bool = Field(False, description="Whether this is code completion task")


class ResponseGeneratorResponse(BaseModel):
    """Response from response generator LLM service."""
    answer: str = Field(..., description="Generated answer")
