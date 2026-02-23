"""
Response generator for formatting final answers.

Implements:
- Answer synthesis from retrieval results
- Code formatting and highlighting
- Citation and source attribution
- Confidence score reporting
"""

from typing import List, Set
from pydantic import BaseModel, Field
from pydantic_ai import Agent as PydanticAgent
from loguru import logger

from ..models.query import UserQuery
from ..models.response import IterationState, FinalResponse, SufficiencyStatus
from ..config.settings import Settings


class AnswerGeneration(BaseModel):
    """Model for LLM-generated answer only."""
    answer: str = Field(..., description="Comprehensive answer analyzing the retrieved code")


class ResponseGenerator:
    """Generates final responses from accumulated retrieval results."""
    
    def __init__(self):
        # Initialize Pydantic AI agent for answer generation only
        # Using Claude for better code understanding and analysis
        self.code_completion = Settings.CODE_COMPLETION
        
        if self.code_completion:
            instructions = """You are a code completion expert. Output ONLY the missing code.

            CRITICAL RULES:
            1. Return ONLY the code that goes inside the function body
            2. NO function signature/header (no 'def', no function name)
            3. NO comments (no #, no docstrings, no explanations)
            4. NO markdown formatting (no ```python, no ```)
            5. Just the raw code implementation
            
            Example - if completing 'def add(a, b):', return only:
                return a + b
            
            NOT:
                def add(a, b):  # WRONG - no function header
                    return a + b
            
            NOT:
                # This adds two numbers  # WRONG - no comments
                return a + b"""
        else:
            instructions = """You are a code analysis expert. Based on retrieved code snippets,
            provide comprehensive answers that:
            1. Directly address the user's query
            2. Analyze and explain the relevant code
            3. Show how different code pieces connect
            4. Highlight important implementation details
            5. Be concise but thorough"""
        
        self.pydantic_agent = Settings.create_pydantic_agent(
            output_type=AnswerGeneration,
            instructions=instructions
        )
    
    async def generate(
        self,
        original_query: UserQuery,
        iteration_state: IterationState
    ) -> FinalResponse:
        """Generate a final response from the iteration state."""
        
        # Deduplicate current top-K snippets
        unique_snippets = self._deduplicate_final_snippets(
            iteration_state.current_top_k_snippets
        )
        logger.debug(f"   Preparing {len(unique_snippets)} unique snippets for answer generation")
        
        # Extract unique source files
        sources = list(set(s.file_path for s in unique_snippets))
        
        # Calculate overall confidence from sufficiency evaluator
        confidence = 1  # Default to lowest confidence
        missing_info = []
        if iteration_state.sufficiency_history:
            last_check = iteration_state.sufficiency_history[-1]
            confidence = last_check.confidence  # 1-5 integer
            missing_info = last_check.missing_info
            if missing_info:
                logger.debug(f"   Missing info: {', '.join(missing_info[:3])}...")
        
        # Build prompt with code context
        prompt = self._build_analysis_prompt(
            original_query.query,
            unique_snippets,
            missing_info
        )
        
        # Generate answer using remote LLM service
        # Note: response_generator_llm is imported at module startup via main.py
        from agentAnalysis.coderag_instrumented.models.llm_models import ResponseGeneratorRequest
        from agentAnalysis.coderag_instrumented.llm_service import response_generator_llm
        
        logger.debug("   Generating answer with LLM...")
        
        # Convert snippets to dict format expected by service
        snippets_dict = [
            {
                'file_path': s.file_path,
                'source_code': s.source_code,
                'start_line': s.start_line,
                'end_line': s.end_line
            }
            for s in unique_snippets
        ]
        
        request = ResponseGeneratorRequest(
            query=original_query.query,
            snippets=snippets_dict,
            missing_info=missing_info,
            code_completion=self.code_completion
        )
        answer_generation = await response_generator_llm(request)
        logger.success(f"   ✓ Generated {len(answer_generation.answer.split())} word answer")
        
        # Construct the complete FinalResponse with all components
        final_response = FinalResponse(
            answer=answer_generation.answer,
            supporting_code=unique_snippets[:Settings.RESPONSE_SNIPPET_LIMIT],  # Top snippets from Settings
            confidence_score=confidence,  # Direct 1-5 integer score
            total_iterations=iteration_state.iteration_number,  # Actual count
            sources_used=sources,  # Extracted from snippets
            metadata={
                "total_snippets_found": len(unique_snippets),
                "queries_tried": iteration_state.query_history,
                "all_retrieved_contexts": unique_snippets[:Settings.RESPONSE_SNIPPET_LIMIT]  # Include top snippets for UI display
            }
        )
        
        return final_response
    
    def _deduplicate_final_snippets(self, snippets):
        """Remove duplicate snippets from final results."""
        seen = set()
        unique = []
        for snippet in snippets:
            key = (snippet.file_path, snippet.start_line, snippet.end_line)
            if key not in seen:
                seen.add(key)
                unique.append(snippet)
        return unique
    
    def _build_analysis_prompt(self, query: str, snippets: List, missing_info: List[str]) -> str:
        """Build a comprehensive prompt for the LLM to analyze code and answer the query."""
        # For code completion, structure the prompt with progressive relevance
        is_completion_task = self.code_completion
        
        # For QA tasks, show query first
        if not is_completion_task:
            prompt = f"User Query: {query}\n\n"
        else:
            prompt = ""  # For completion, we'll add the query AFTER the examples
        
        if snippets:
            # Reverse order for completion tasks (least → most relevant)
            snippets_to_show = snippets[::-1] if is_completion_task else snippets
            
            if is_completion_task:
                prompt += "# Here are some relevant code fragments from other files of the repo:\n"
                prompt += "="*50 + "\n\n"
            else:
                prompt += "Retrieved Code Snippets:\n" + "="*50 + "\n\n"
            
            for i, snippet in enumerate(snippets_to_show, 1):
                if is_completion_task:
                    prompt += f"# Context {i}/{len(snippets_to_show)}\n"
                else:
                    prompt += f"Snippet {i}:\n"
                
                prompt += f"File: {snippet.file_path}\n"
                prompt += f"Lines: {snippet.start_line}-{snippet.end_line}\n"
                if snippet.qualified_name:
                    prompt += f"Function/Class: {snippet.qualified_name}\n"
                
                # Add retrieval strategy if available
                if hasattr(snippet, 'retrieval_strategy') and snippet.retrieval_strategy:
                    prompt += f"Retrieved via: {snippet.retrieval_strategy.upper()}\n"
                
                prompt += f"Relevance Score: {snippet.relevance_score:.2f}\n"
                prompt += f"Code:\n```python\n{snippet.source_code}\n```\n\n"
        else:
            prompt += "No code snippets were retrieved.\n\n"
        
        if missing_info and not is_completion_task:
            prompt += "Note - The following information may be missing or incomplete:\n"
            for item in missing_info:
                prompt += f"- {item}\n"
            prompt += "\n"
        
        # Different instructions for completion vs analysis tasks
        if is_completion_task:
            # NOW add the incomplete code context AFTER showing examples
            prompt += "="*50 + "\n"
            prompt += f"NOW COMPLETE THIS CODE:\n{query}\n\n"
            prompt += """OUTPUT ONLY THE MISSING CODE:
- NO function headers or signatures
- NO comments or explanations
- NO markdown formatting
- NO docstrings
- Just the raw implementation code that goes inside the function body

Example: If function is 'def add(a, b):', output only:
    return a + b

DO NOT include the 'def' line or any comments."""
        else:
            prompt += """Based on the retrieved code snippets above, provide a comprehensive answer that:
1. Directly addresses the user's query
2. Explains how the code works
3. Shows connections between different code pieces
4. Mentions any limitations if information is incomplete

Be specific and reference the actual code in your explanation."""
        
        return prompt