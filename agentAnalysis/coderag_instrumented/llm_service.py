"""
LLM Service Implementation.

This module provides 5 independent LLM services that can be deployed as microservices.
Each service wraps a specific LLM call from the CodeRAG agent system.
"""

import sys
from pathlib import Path
from typing import List, Optional

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from fast_service.description.runtime import RequestContext
from agentAnalysis.coderag_instrumented.service_manager import fast_service_manager
from agentAnalysis.coderag_instrumented.models.llm_models import (
    QueryAnalyzerRequest, QueryAnalyzerResponse,
    CypherGeneratorRequest, CypherGeneratorResponse,
    SufficiencyEvaluatorRequest, SufficiencyEvaluatorResponse,
    QueryRefinementRequest, QueryRefinementResponse,
    ResponseGeneratorRequest, ResponseGeneratorResponse
)
from coderag.config.settings import Settings
from coderag.models.query import QueryIntent
from coderag.models.response import SufficiencyCheck, SufficiencyStatus


@fast_service_manager.async_fast_service
async def query_analyzer_llm(request: QueryAnalyzerRequest, context: RequestContext = None) -> QueryAnalyzerResponse:
    """
    Analyze user query to extract intent and generate focused text queries.
    
    This service wraps the QueryAnalyzer's LLM call.
    """
    # Create Pydantic AI agent
    agent = Settings.create_pydantic_agent(
        output_type=QueryIntent,
        instructions=request.system_prompt
    )
    
    # Run the analysis
    result = await agent.run(request.start_prompt)
    intent = result.output
    
    return QueryAnalyzerResponse(
        analysis=intent.analysis,
        text_queries=intent.text_queries
    )


@fast_service_manager.async_fast_service
async def cypher_generator_llm(request: CypherGeneratorRequest, context: RequestContext = None) -> CypherGeneratorResponse:
    """
    Generate Cypher queries based on user analysis and text queries.
    
    This service wraps the GraphAgent's Cypher generation LLM call.
    """
    from coderag.agents.graph.graph import CypherQueryOutput
    
    # Format the prompt
    text_queries_formatted = '\n'.join(f'- {q}' for q in request.text_queries)
    cypher_prompt = request.cypher_prompt_template.replace("{user_analysis}", request.user_analysis)
    cypher_prompt = cypher_prompt.replace("{text_queries}", text_queries_formatted)
    
    # Create Pydantic AI agent
    agent = Settings.create_pydantic_agent(
        output_type=CypherQueryOutput,
        instructions=request.system_prompt
    )
    
    # Generate Cypher queries
    result = await agent.run(cypher_prompt)
    cypher_output = result.output
    
    return CypherGeneratorResponse(
        cypher_queries=cypher_output.cypher_queries,
        explanation=cypher_output.explanation
    )


@fast_service_manager.async_fast_service
async def sufficiency_evaluator_llm(request: SufficiencyEvaluatorRequest, context: RequestContext = None) -> SufficiencyEvaluatorResponse:
    """
    Evaluate if retrieved information is sufficient to answer the query.
    
    This service wraps the SufficiencyEvaluator's LLM call.
    """
    # Create Pydantic AI agent
    instructions = """You are an evaluator that analyzes query-snippet pairs to determine sufficiency.
    
    Given a user query and retrieved code snippets, you must:
    1. List what information the snippets DO provide (provided_info) that helps answer the query
    2. List what information is MISSING (missing_info) to fully answer the query
    3. Generate a confidence score (1-5) based on how complete the information is
    4. Write an explanation that compares provided vs missing info
    5. Based on your explanation, decide if we should iterate (should_iterate)
    
    IMPORTANT - Output format requirements:
    - status: Must be exactly "sufficient" or "insufficient" (lowercase string)
    - confidence: Must be an integer between 1 and 5
    - provided_info: Must be a list of strings
    - missing_info: Must be a list of strings
    - explanation: Must be a string
    - should_iterate: Must be boolean"""
    
    agent = Settings.create_pydantic_agent(
        output_type=SufficiencyCheck,
        instructions=instructions
    )
    
    # Build prompt
    prompt = f"""Evaluate sufficiency for answering this query:

Query: {request.query_text}

Retrieved Code Snippets:
{request.snippets_summary}

Statistics:
- Total snippets: {request.num_snippets}
- Average relevance score: {request.avg_score:.3f}
- Highest score: {request.max_score:.3f}
- Current iteration: {request.iteration}/{request.max_iterations}

Analyze what information these snippets provide and what's missing to answer the query."""
    
    # Evaluate sufficiency
    result = await agent.run(prompt)
    sufficiency_check = result.output
    
    # Convert to response model
    return SufficiencyEvaluatorResponse(
        status=sufficiency_check.status.value if hasattr(sufficiency_check.status, 'value') else sufficiency_check.status,
        confidence=sufficiency_check.confidence,
        provided_info=sufficiency_check.provided_info,
        missing_info=sufficiency_check.missing_info,
        explanation=sufficiency_check.explanation,
        should_iterate=sufficiency_check.should_iterate
    )


@fast_service_manager.async_fast_service
async def query_refinement_llm(request: QueryRefinementRequest, context: RequestContext = None) -> QueryRefinementResponse:
    """
    Refine query with method-specific strategies for next iteration.
    
    This service wraps the QueryRefinement's LLM call.
    """
    from coderag.models.query import RefinedQueryOnly
    
    # Build instructions based on code completion mode
    if request.code_completion:
        instructions = """You are a code completion query refinement expert. Generate three refined queries using a hybrid approach.

OUTPUT FORMAT - You MUST provide exactly these three fields with non-empty strings:
{
    "ngram_refined_query": "keywords from predicted code + original context identifiers",
    "embedding_refined_query": "find similar implementations to [predicted] that complete [original intent]",
    "graph_refined_query": "relationships with predicted classes/methods"
}

RULES:
1. Each field MUST have at least 5 words
2. NEVER use null, None, or empty strings
3. Be specific and actionable"""
    else:
        instructions = """You are a query refinement expert. Generate three refined queries.

OUTPUT FORMAT - You MUST provide exactly these three fields with non-empty strings:
{
    "ngram_refined_query": "space-separated important keywords, variables, classes and function names",
    "embedding_refined_query": "natural language description of what are still missing",
    "graph_refined_query": "query for code relationships and dependencies"
}

RULES:
1. Each field MUST have at least 5 words
2. NEVER use null, None, or empty strings
3. Be specific and actionable"""
    
    agent = Settings.create_pydantic_agent(
        output_type=RefinedQueryOnly,
        instructions=instructions
    )
    
    # Build prompt
    provided_str = ", ".join(request.provided_info) if request.provided_info else "none"
    missing_str = ", ".join(request.missing_info) if request.missing_info else "none identified"
    
    if request.code_completion and request.predicted_code:
        prompt = f"""
Original Query: {request.original_query}

Predicted Code from Previous Iteration:
{request.predicted_code}

Information Already Found: {provided_str}
Information Still Missing: {missing_str}

Based on the predicted code and original context, generate refined queries.
"""
    else:
        prompt = f"""
Original Query: {request.original_query}

Information Already Found: {provided_str}
Information Still Missing: {missing_str}
Generate three refined queries based on the above context.
"""
    
    # Generate refined queries
    result = await agent.run(prompt)
    refined_query_only = result.output
    
    return QueryRefinementResponse(
        ngram_refined_query=refined_query_only.ngram_refined_query,
        embedding_refined_query=refined_query_only.embedding_refined_query,
        graph_refined_query=refined_query_only.graph_refined_query
    )


@fast_service_manager.async_fast_service
async def response_generator_llm(request: ResponseGeneratorRequest, context: RequestContext = None) -> ResponseGeneratorResponse:
    """
    Generate final response from accumulated retrieval results.
    
    This service wraps the ResponseGenerator's LLM call.
    """
    from coderag.orchestrators.response import AnswerGeneration
    
    # Build instructions based on code completion mode  
    if request.code_completion:
        instructions = """You are a code completion expert. Output ONLY the missing code.

CRITICAL RULES:
1. Return ONLY the code that goes inside the function body
2. NO function signature/header (no 'def', no function name)
3. NO comments (no #, no docstrings, no explanations)
4. NO markdown formatting (no ```python, no ```)
5. Just the raw code implementation"""
    else:
        instructions = """You are a code analysis expert. Based on retrieved code snippets,
provide comprehensive answers that:
1. Directly address the user's query
2. Analyze and explain the relevant code
3. Show how different code pieces connect
4. Highlight important implementation details
5. Be concise but thorough"""
    
    agent = Settings.create_pydantic_agent(
        output_type=AnswerGeneration,
        instructions=instructions
    )
    
    # Build prompt with code context
    snippets_text = ""
    for i, snippet in enumerate(request.snippets[:5], 1):
        file_path = snippet.get('file_path', 'unknown')
        code = snippet.get('source_code', '')
        snippets_text += f"\n--- Snippet {i} from {file_path} ---\n{code}\n"
    
    missing_text = ", ".join(request.missing_info) if request.missing_info else "none"
    
    prompt = f"""Query: {request.query}

Retrieved Code Snippets:
{snippets_text}

Missing Information: {missing_text}

Based on the above code snippets, provide your answer."""
    
    # Generate answer
    result = await agent.run(prompt)
    answer_generation = result.output
    
    return ResponseGeneratorResponse(
        answer=answer_generation.answer
    )
