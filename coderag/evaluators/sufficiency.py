"""
Sufficiency evaluator for retrieval results.

Implements:
- Information completeness checking
- Answer quality assessment
- Coverage metrics calculation
- Iteration decision logic
"""

from typing import List
from pydantic_ai import Agent as PydanticAgent
from loguru import logger

from ..models.query import UserQuery, RefinedQuery
from ..models.response import RerankResult, SufficiencyCheck, SufficiencyStatus
from ..config.settings import Settings


class SufficiencyEvaluator:
    """Evaluates if retrieved information is sufficient to answer the query."""
    
    def __init__(self):
        # Initialize Pydantic AI agent for sufficiency evaluation
        self.pydantic_agent = Settings.create_pydantic_agent(
            output_type=SufficiencyCheck,
            instructions="""You are an evaluator that analyzes query-snippet pairs to determine sufficiency.
            
            Given a user query and retrieved code snippets, you must:
            1. List what information the snippets DO provide (provided_info) that helps answer the query
            2. List what information is MISSING (missing_info) to fully answer the query
            3. Generate a confidence score (1-5) based on how complete the information is:
               - 1: Little to no useful information provided
               - 2: Some useful information, but mostly missing
               - 3: Moderate information, about half of what's needed
               - 4: Most information provided, minor gaps
               - 5: Complete information to fully answer the query
            4. Write an explanation that compares provided vs missing info to justify the sufficiency status
            5. Based on your explanation, decide if we should iterate (should_iterate)
            
            Decision logic:
            - If provided_info covers all key aspects → SUFFICIENT, no iteration needed
            - If missing critical information → INSUFFICIENT, should iterate (unless max iterations reached)
            - Be strict but fair: Mark SUFFICIENT only if the query can be properly answered with the provided snippets
            
            Special case - Code Completion/Generation Queries:
            - If the query asks to complete, generate or write new code, the exact implementation won't exist
            - Mark SUFFICIENT if enough supporting context is found (patterns, utilities, similar code)
            - Focus on whether there's enough context to guide the implementation, not finding exact code
            
            IMPORTANT - Output format requirements:
            - status: Must be exactly "sufficient" or "insufficient" (lowercase string)
            - confidence: Must be an integer between 1 and 5
            - provided_info: Must be a list of strings (can be empty list [])
            - missing_info: Must be a list of strings (can be empty list [])
            - explanation: Must be a string
            - should_iterate: Must be boolean (true or false)"""
        )
    
    async def evaluate(
        self,
        query: UserQuery | RefinedQuery,
        reranked_results: RerankResult,
        iteration: int = 1,
        max_iterations: int = 3
    ) -> SufficiencyCheck:
        """
        Evaluate if the retrieved results are sufficient to answer the query.
        
        Analyzes query and snippets together to determine:
        - What has been provided
        - What is missing  
        - Confidence score
        - Explanation of sufficiency
        - Whether to iterate
        """
        
        # Get query text based on type
        if isinstance(query, UserQuery):
            query_text = query.query
        else:
            # For RefinedQuery, use original_query
            query_text = query.original_query
        
        # Handle empty results
        if not reranked_results.ranked_snippets:
            return SufficiencyCheck(
                status=SufficiencyStatus.INSUFFICIENT,
                confidence=1,
                provided_info=[],
                missing_info=["Any relevant code snippets"],
                explanation="No code snippets were retrieved. Need to search with different terms.",
                should_iterate=iteration < max_iterations
            )
        
        # Prepare context for evaluation
        context = self._prepare_context(query_text, reranked_results)
        
        try:
            # Use Pydantic AI to evaluate sufficiency
            prompt = f"""Evaluate sufficiency for answering this query:

Query: {query_text}

Retrieved Code Snippets:
{context['snippets_summary']}

Statistics:
- Total snippets: {context['num_snippets']}
- Average relevance score: {context['avg_score']:.3f}
- Highest score: {context['max_score']:.3f}
- Current iteration: {iteration}/{max_iterations}

REQUIRED OUTPUT FORMAT:
You MUST return a JSON object with exactly these fields:
{{
    "status": "sufficient" or "insufficient",
    "confidence": 1 to 5 (integer: 1=little info, 2=some info, 3=moderate, 4=most info, 5=complete),
    "provided_info": ["list", "of", "found", "information"],
    "missing_info": ["list", "of", "missing", "information"],
    "explanation": "Brief explanation of why the information is sufficient or insufficient",
    "should_iterate": true or false
}}

Rules:
- status: MUST be one of the two exact strings: "sufficient", "insufficient" (lowercase)
- confidence: MUST be an integer from 1 to 5:
  * 1 = Little to no useful information provided
  * 2 = Some useful information, but mostly missing critical parts
  * 3 = Moderate information, about half of what's needed
  * 4 = Most information provided, only minor gaps
  * 5 = Complete information to fully answer the query
- provided_info: MUST be a non-empty list of strings describing what was found
- missing_info: MUST be a list (can be empty if status is SUFFICIENT)
- explanation: MUST be a string explaining your assessment
- should_iterate: MUST be a boolean (true/false)

IMPORTANT - Code Completion/Generation Tasks:
If the query asks to complete, generate, or write new code (e.g., "complete this function", "implement X feature", "write code to do Y"):
- The RAG system CANNOT retrieve the exact missing implementation
- Consider the results SUFFICIENT if you have gathered:
  * Similar implementations or patterns that can guide the completion
  * Related utility functions, APIs, or helper methods
  * Context about how similar code is structured in the codebase
  * Relevant imports, dependencies, or configuration
- Focus on whether there's enough context to write the code, not whether the exact code was found

Analyze what information these snippets provide and what's missing to answer the query."""

            # Call remote LLM service (import here to ensure setup_client_mode is called first)
            from agentAnalysis.coderag_instrumented.llm_service import sufficiency_evaluator_llm
            from agentAnalysis.coderag_instrumented.models.llm_models import SufficiencyEvaluatorRequest
            
            request = SufficiencyEvaluatorRequest(
                query_text=query_text,
                snippets_summary=context['snippets_summary'],
                num_snippets=context['num_snippets'],
                avg_score=context['avg_score'],
                max_score=context['max_score'],
                iteration=iteration,
                max_iterations=max_iterations
            )
            response = await sufficiency_evaluator_llm(request)
            
            # Convert Response to SufficiencyCheck
            status_value = response.status.lower() if isinstance(response.status, str) else response.status
            sufficiency_check = SufficiencyCheck(
                status=SufficiencyStatus.SUFFICIENT if status_value == "sufficient" else SufficiencyStatus.INSUFFICIENT,
                confidence=response.confidence,
                provided_info=response.provided_info,
                missing_info=response.missing_info,
                explanation=response.explanation,
                should_iterate=response.should_iterate
            )

            # Override should_iterate based on iteration count and status
            if iteration >= max_iterations:
                sufficiency_check.should_iterate = False
            elif sufficiency_check.status == SufficiencyStatus.SUFFICIENT:
                sufficiency_check.should_iterate = False
            # If insufficient and we can iterate, let the AI's decision stand
            
            return sufficiency_check
            
        except Exception as e:
            # Return a fallback sufficiency check instead of None
            return SufficiencyCheck(
                status=SufficiencyStatus.INSUFFICIENT,
                confidence=1,  # Lowest confidence due to evaluation failure
                provided_info=["Unable to analyze - evaluation failed"],
                missing_info=["Unable to determine missing information"],
                should_iterate=iteration < max_iterations  # Continue if we can
            )
    
    def _prepare_context(self, query_text: str, reranked_results: RerankResult) -> dict:
        """Prepare context for the AI evaluation."""
        
        snippets_summary = []
        for i, (snippet, score) in enumerate(
            zip(reranked_results.ranked_snippets[:5], reranked_results.rerank_scores[:5]), 1
        ):
            summary = f"\n{i}. File: {snippet.file_path}"
            summary += f"\n   Lines: {snippet.start_line}-{snippet.end_line}"
            summary += f"\n   Score: {score:.3f}"
            
            if snippet.qualified_name:
                summary += f"\n   Name: {snippet.qualified_name}"
            
            if hasattr(snippet, 'retrieval_strategy') and snippet.retrieval_strategy:
                summary += f"\n   Strategy: {snippet.retrieval_strategy}"
            
            code_preview = snippet.source_code
            summary += f"\n   Code:\n{self._indent_code(code_preview)}"
            
            snippets_summary.append(summary)
        
        return {
            'snippets_summary': '\n'.join(snippets_summary),
            'num_snippets': len(reranked_results.ranked_snippets),
            'avg_score': sum(reranked_results.rerank_scores) / len(reranked_results.rerank_scores),
            'max_score': max(reranked_results.rerank_scores)
        }
    
    def _indent_code(self, code: str, indent: str = "      ") -> str:
        """Indent code for display."""
        return '\n'.join(indent + line for line in code.split('\n'))
