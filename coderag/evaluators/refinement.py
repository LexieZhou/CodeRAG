"""
Query refinement for iterative improvement with method-specific strategies.

Implements:
- NGram refinement: Predicts likely code elements and keywords
- Embedding refinement: Identifies missing semantic concepts
- Graph refinement: Specifies known elements and relationship queries
"""

from typing import List
from pydantic_ai import Agent as PydanticAgent
from loguru import logger

from ..utils.beautiful_logger import log_query
from ..models.query import UserQuery, RefinedQueryOnly, RefinedQuery
from ..models.retrieval import CodeSnippet
from ..models.response import SufficiencyCheck, RerankResult
from ..config.settings import Settings


class QueryRefinement:
    """
    Refines queries with method-specific strategies for each retrieval agent.
    
    - NGram: Predicts likely function names, variables, and code patterns
    - Embedding: Describes missing semantic concepts and functionality
    - Graph: Specifies found elements and relationships to explore
    """
    
    def __init__(self):
        """Initialize the query refinement evaluator with Pydantic AI agent."""
        self.code_completion = Settings.CODE_COMPLETION
        
        # Different instructions for code completion vs QA
        if self.code_completion:
            instructions = """You are a code completion query refinement expert. Generate three refined queries using a hybrid approach.

            STRATEGY:
            - For NGram: Extract key identifiers from BOTH predicted code AND original context
            - For Embedding: Find implementations similar to predicted pattern that complete original intent
            - For Graph: Search for relationships involving predicted classes/methods
            
            OUTPUT FORMAT - You MUST provide exactly these three fields with non-empty strings:
            {
                "ngram_refined_query": "keywords from predicted code + original context identifiers",
                "embedding_refined_query": "find similar implementations to [predicted] that complete [original intent]",
                "graph_refined_query": "relationships with predicted classes/methods"
            }
            
            RULES:
            1. Each field MUST have at least 5 words
            2. NEVER use null, None, or empty strings
            3. Be specific and actionable
            
            Examples:
            - ngram_refined_query: "process_data handle_request user_auth login validate_token session_manager"
            - embedding_refined_query: "Code that handles user authentication with token validation and session management"
            - graph_refined_query: "Find methods that call authenticate and classes implementing AuthInterface"
            """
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
            3. Be specific and actionable
            
            Examples:
            - ngram_refined_query: "process_data handle_request user_auth login validate_token session_manager"
            - embedding_refined_query: "Code that handles user authentication with token validation and session management"
            - graph_refined_query: "Find methods that call authenticate and classes implementing AuthInterface"
            """
        
        self.pydantic_agent = Settings.create_pydantic_agent(
            output_type=RefinedQueryOnly,
            instructions=instructions
        )
    
    async def refine(
        self,
        original_query: UserQuery,
        previous_results: RerankResult,
        sufficiency_check: SufficiencyCheck,
        iteration_count: int,
        predicted_code: str = None
    ) -> RefinedQuery:
        """
        Refine the query with method-specific strategies.
        
        Args:
            original_query: The original user query
            previous_results: Results from previous iteration
            sufficiency_check: Analysis of what information is missing
            iteration_count: Current iteration number
            
        Returns:
            RefinedQuery with method-specific refined queries
        """
        provided_info = sufficiency_check.provided_info
        missing_info = sufficiency_check.missing_info
        
        # Prepare prompt for Pydantic AI agent
        prompt = self._build_refinement_prompt(
            original_query.query,
            previous_results.ranked_snippets,
            provided_info,
            missing_info,
            iteration_count,
            predicted_code
        )
        
        try:
            # Generate refined queries using remote LLM service (import here for lazy loading)
            from agentAnalysis.coderag_instrumented.llm_service import query_refinement_llm
            from agentAnalysis.coderag_instrumented.models.llm_models import QueryRefinementRequest
            
            request = QueryRefinementRequest(
                original_query=original_query.query,
                provided_info=provided_info,
                missing_info=missing_info,
                predicted_code=predicted_code,
                code_completion=self.code_completion
            )
            refined_query_only = await query_refinement_llm(request)  # This is RefinedQueryOnly
            
            # Convert RefinedQueryOnly to RefinedQuery with additional fields
            # For code completion with predicted code, use it directly for NGram
            if self.code_completion and predicted_code and iteration_count > 1:
                refined_query = RefinedQuery(
                    original_query=original_query.query,
                    iteration_count=iteration_count,
                    previous_snippets=previous_results.ranked_snippets if previous_results.ranked_snippets else [],
                    ngram_refined_query=predicted_code,  # Use predicted code directly for NGram
                    embedding_refined_query=refined_query_only.embedding_refined_query,
                    graph_refined_query=refined_query_only.graph_refined_query
                )
                logger.debug(f"Using predicted code directly for NGram query in iteration {iteration_count}")
            else:
                refined_query = RefinedQuery(
                    original_query=original_query.query,
                    iteration_count=iteration_count,
                    previous_snippets=previous_results.ranked_snippets if previous_results.ranked_snippets else [],
                    ngram_refined_query=refined_query_only.ngram_refined_query,
                    embedding_refined_query=refined_query_only.embedding_refined_query,
                    graph_refined_query=refined_query_only.graph_refined_query
                )
            
            # Log the refined queries using beautiful logger
            log_query(refined_query.ngram_refined_query, "ngram")
            log_query(refined_query.embedding_refined_query, "embedding")
            log_query(refined_query.graph_refined_query, "cypher")
            
            return refined_query
            
        except Exception as e:
            logger.error(f"Error during query refinement: {str(e)}")
            logger.warning("Falling back to default refinement queries")
            
            # Create fallback refined query
            fallback_query = RefinedQuery(
                original_query=original_query.query,
                iteration_count=iteration_count,
                previous_snippets=previous_results.ranked_snippets if previous_results.ranked_snippets else [],
                ngram_refined_query=self._generate_fallback_ngram_query(original_query.query, missing_info),
                embedding_refined_query=self._generate_fallback_embedding_query(original_query.query, missing_info),
                graph_refined_query=self._generate_fallback_graph_query(original_query.query, provided_info)
            )
            
            return fallback_query
    
    def _build_refinement_prompt(
        self,
        original_query: str,
        previous_snippets: List[CodeSnippet],
        provided_info: List[str],
        missing_info: List[str],
        iteration: int,
        predicted_code: str = None
    ) -> str:
        """Build the prompt for the refinement agent."""
        provided_str = ", ".join(provided_info) if provided_info else "none"
        missing_str = ", ".join(missing_info) if missing_info else "none identified"
        
        # Add predicted code context for code completion tasks
        if self.code_completion and predicted_code:
            prompt = f"""
        Original Query: {original_query}
        
        Predicted Code from Previous Iteration:
        {predicted_code}
        
        Information Already Found: {provided_str}
        Information Still Missing: {missing_str}
        
        Based on the predicted code and original context, generate refined queries:
        
        OUTPUT FORMAT - You MUST provide exactly these three fields:
        {{
            "ngram_refined_query": "Extract key identifiers, function names, and variables from BOTH the predicted code AND original context (minimum 5 words)",
            "embedding_refined_query": "Find implementations similar to the predicted pattern that complete the original intent: {original_query}",
            "graph_refined_query": "Search for relationships and dependencies involving the predicted classes/methods from the code above"
        }}
        """
        else:
            prompt = f"""
        Original Query: {original_query}
        
        Information Already Found: {provided_str}
        Information Still Missing: {missing_str}
        Generate three refined queries based on the above context.
        
        OUTPUT FORMAT - You MUST provide exactly these three fields:
        {{
            "ngram_refined_query": "space-separated important keywords, variables, class and function names (minimum 5 words)",
            "embedding_refined_query": "natural language description of what are still missing",
            "graph_refined_query": "query for code relationships and dependencies"
        }}
        
        Query Guidelines:
        - ngram: Keywords, function/class names, include variations (snake_case, camelCase, PascalCase)
        - embedding: Describe missing functionality conceptually
        - graph: Specify relationships like "methods calling X" or "classes extending Y"
        """
        
        return prompt
    
    def _generate_fallback_ngram_query(self, original_query: str, missing_info: List[str]) -> str:
        """Generate a fallback NGram query based on original query and missing info."""
        # Extract potential keywords from original query and missing info
        keywords = []
        
        # Simple keyword extraction from original query
        words = original_query.lower().split()
        for word in words:
            if len(word) > 3 and word not in ['find', 'where', 'what', 'which', 'that', 'this']:
                keywords.append(word)
        
        # Add keywords from missing info
        for info in missing_info[:3]:  # Limit to first 3 missing items
            info_words = info.lower().split()[:2]  # Take first 2 words
            keywords.extend(info_words)
        
        return ' '.join(keywords) if keywords else 'code implementation function class method'
    
    def _generate_fallback_embedding_query(self, original_query: str, missing_info: List[str]) -> str:
        """Generate a fallback embedding query describing semantic concepts."""
        if missing_info:
            missing_str = ', '.join(missing_info[:3])
            return f"Search for code that implements: {missing_str}. Looking for {original_query}"
        return f"Find code semantically related to: {original_query}"
    
    def _generate_fallback_graph_query(self, original_query: str, provided_info: List[str]) -> str:
        """Generate a fallback graph query for relationship exploration."""
        if provided_info:
            return f"Find relationships and dependencies for: {', '.join(provided_info[:2])}. Explore connections related to {original_query}"
        return f"Explore code structure and relationships for: {original_query}"
    