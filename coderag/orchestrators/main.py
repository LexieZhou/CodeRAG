"""
Main orchestrator for the iterative retrieval loop.

Implements:
- Query processing pipeline
- Iteration control logic
- State management across iterations
- Final response generation coordination
"""

import asyncio
from typing import Optional, Union, List
from loguru import logger

from ..config.settings import Settings
from ..utils.beautiful_logger import (
    log_iteration, log_confidence,
    log_status, log_section
)
from ..models.query import UserQuery, RefinedQuery
from ..models.response import IterationState, FinalResponse, SufficiencyStatus, RerankResult
from ..models.retrieval import CombinedResults, CodeSnippet
from ..orchestrators.retrieval import RetrievalOrchestrator
# from ..agents.reranker import RerankingAgent  # Replaced with QwenReranker
from ..agents.reranker_qwen import QwenReranker
from ..evaluators.sufficiency import SufficiencyEvaluator
from ..evaluators.refinement import QueryRefinement
from ..orchestrators.response import ResponseGenerator


class MainOrchestrator:
    """Main orchestrator controlling the iterative retrieval loop."""
    
    def __init__(self, repo_path: str = None, max_iterations: int = None):
        """Initialize the main orchestrator.
        
        Args:
            repo_path: Path to repository to analyze (optional, defaults to Settings.REPO_PATH)
            max_iterations: Max iterations override (optional, defaults to Settings.MAX_ITERATIONS)
        """
        # Use repo_path from parameter or Settings
        self.repo_path = repo_path or Settings.REPO_PATH
        
        # Max iterations can be overridden, everything else from Settings
        self.max_iterations = max_iterations if max_iterations is not None else Settings.MAX_ITERATIONS
        self.window_size = Settings.WINDOW_SIZE
        self.slice_size = Settings.SLICE_SIZE
        self.use_ast_windows = Settings.USE_AST_WINDOWS
        self.top_k = Settings.TOP_K
        self.code_completion = Settings.CODE_COMPLETION
        self.use_mmr = Settings.RERANKER_USE_MMR
        self.diversity_weight = Settings.RERANKER_DIVERSITY_WEIGHT
        
        # Log the window strategy being used
        window_type = "AST-based" if self.use_ast_windows else "line-based"
        task_type = "code completion" if self.code_completion else "QA"
        logger.info(f"Initializing MainOrchestrator with {window_type} windowing for {task_type} task")
        
        self.retrieval_orchestrator = RetrievalOrchestrator(repo_path=self.repo_path)
        # self.reranking_agent = QwenReranker(repo_path=self.repo_path)  # ⚠️ DISABLED FOR TESTING
        self.sufficiency_evaluator = SufficiencyEvaluator()
        self.query_refinement = QueryRefinement()
        self.response_generator = ResponseGenerator()
    
    async def process_query(self, user_query: UserQuery) -> FinalResponse:
        """Process a user query through the iterative retrieval loop."""
        
        # Initialize iteration state
        state = IterationState(max_iterations=self.max_iterations)
        current_query: Union[UserQuery, RefinedQuery] = user_query
        
        while state.should_continue and state.iteration_number <= state.max_iterations:
            log_iteration(state.iteration_number, state.max_iterations)
            
            # Step 1: Parallel retrieval
            if isinstance(current_query, RefinedQuery):
                logger.debug(f"   Using refined queries for each strategy")
            
            combined_results = await self.retrieval_orchestrator.retrieve_parallel(
                current_query,
                iteration=state.iteration_number
                # max_results will use Settings.TOP_K by default
            )
            log_status(f"Retrieved {combined_results.total_snippets} unique snippets", "success")
            
            # Step 2: Prepare snippets for reranking
            if state.iteration_number == 1:
                snippets_to_rerank = combined_results
            else:
                # Subsequent iterations: combine previous top-K with new snippets
                logger.debug(f"   Merging {len(state.current_top_k_snippets)} previous top-K with new results")
                combined_results = self._merge_with_previous_top_k(
                    state.current_top_k_snippets,
                    combined_results
                )
                snippets_to_rerank = combined_results
            
            # Step 3: Rerank results
            # ⚠️ TEMPORARILY DISABLED FOR TESTING
            # For code completion iteration 2+, use predicted code for better reranking
            # reranked = await self.reranking_agent.rerank(
            #     user_query, 
            #     snippets_to_rerank,
            #     predicted_code=state.predicted_code if self.code_completion and state.iteration_number > 1 else None,
            #     code_completion=self.code_completion
            # )
            # log_status(f"Reranked to top-{len(reranked.ranked_snippets)} snippets", "success")
            
            # TEMPORARY: Skip reranking, use all retrieved snippets directly
            all_snippets = []
            if snippets_to_rerank.ngram_results:
                all_snippets.extend(snippets_to_rerank.ngram_results)
            if snippets_to_rerank.embedding_results:
                all_snippets.extend(snippets_to_rerank.embedding_results)
            if snippets_to_rerank.graph_results:
                all_snippets.extend(snippets_to_rerank.graph_results)
            
            # Deduplicate by (file_path, start_line, end_line)
            seen = set()
            unique_snippets = []
            for snippet in all_snippets:
                key = (snippet.file_path, snippet.start_line, snippet.end_line)
                if key not in seen:
                    seen.add(key)
                    unique_snippets.append(snippet)
            
            # Take top-K snippets (based on existing scores or just first N)
            top_k_snippets = unique_snippets[:self.top_k]
            
            reranked = RerankResult(
                ranked_snippets=top_k_snippets,
                rerank_scores=[1.0] * len(top_k_snippets),  # Dummy scores
                top_k=len(top_k_snippets)
            )
            logger.info(f"⚠️  Reranking DISABLED - using {len(reranked.ranked_snippets)} retrieved snippets directly")
            
            # Update current top-K snippets in state
            state.current_top_k_snippets = reranked.ranked_snippets
            
            # Step 4: Check sufficiency
            sufficiency = await self.sufficiency_evaluator.evaluate(
                user_query,
                reranked,
                iteration=state.iteration_number,
                max_iterations=state.max_iterations
            )
            state.sufficiency_history.append(sufficiency)
            
            log_confidence(
                sufficiency.confidence,
                sufficiency.status.value,
                sufficiency.explanation
            )
            
            # Step 5: Decide whether to continue
            if sufficiency.status == SufficiencyStatus.SUFFICIENT:
                log_status("Sufficient information found!", "success")
                state.should_continue = False
                break
            elif not sufficiency.should_iterate: # Cannot improve further
                log_status("Max iterations reached or cannot improve", "warning")
                state.should_continue = False
                break
            else: # Continue to next iteration
                # Step 6: If code completion, generate and store predicted code
                if self.code_completion and state.iteration_number == 1:
                    # Generate initial prediction for use in refinement
                    logger.debug("Generating initial code prediction for refinement...")
                    temp_response = await self.response_generator.generate(
                        user_query,
                        state
                    )
                    state.predicted_code = temp_response.answer
                    logger.debug(f"Predicted code stored: {state.predicted_code[:100]}...")
                
                # Step 7: Refine query for next iteration
                refined_query = await self.query_refinement.refine(
                    user_query,
                    reranked,
                    sufficiency,
                    state.iteration_number + 1,
                    predicted_code=state.predicted_code if self.code_completion else None
                )
                current_query = refined_query
                
                # Track refined queries in state
                state.query_history.append(f"NGram: {refined_query.ngram_refined_query[:50]}...")
                state.query_history.append(f"Embedding: {refined_query.embedding_refined_query[:50]}...")
                state.query_history.append(f"Graph: {refined_query.graph_refined_query[:50]}...")
                state.iteration_number += 1
                
                logger.debug(f"      NGram: {refined_query.ngram_refined_query[:80]}...")
                logger.debug(f"      Embed: {refined_query.embedding_refined_query[:80]}...")
                logger.debug(f"      Graph: {refined_query.graph_refined_query[:80]}...")
        
        # Step 7: Generate final response
        log_section("Final Answer")
        log_status("Generating final answer...", "info")
        final_response = await self.response_generator.generate(
            user_query,
            state
        )
        
        return final_response
    
    def _merge_with_previous_top_k(
        self,
        previous_top_k: List[CodeSnippet],
        new_results: CombinedResults
    ) -> CombinedResults:
        """
        Merge previous top-K snippets with new retrieval results.
        
        Args:
            previous_top_k: Top snippets from previous iteration
            new_results: New retrieval results from current iteration
            
        Returns:
            CombinedResults with merged snippets
        """
        # Add previous top-K to the appropriate result lists
        # We'll add them to a synthetic "previous" category
        merged_results = CombinedResults(
            ngram_results=new_results.ngram_results,
            embedding_results=new_results.embedding_results,
            graph_results=new_results.graph_results,
            total_snippets=new_results.total_snippets + len(previous_top_k),
            query_id=new_results.query_id,
            iteration=new_results.iteration
        )
        
        # Add previous top-K while preserving their original retrieval strategy
        if previous_top_k:
            # Mark them as from previous iteration for debugging
            for snippet in previous_top_k:
                if not hasattr(snippet, 'metadata'):
                    snippet.metadata = {}
                snippet.metadata['from_previous_iteration'] = True
                
                # Add to the appropriate result list based on original strategy
                strategy = getattr(snippet, 'retrieval_strategy', 'embedding')
                if strategy == 'ngram':
                    merged_results.ngram_results = [snippet] + merged_results.ngram_results
                elif strategy == 'graph':
                    merged_results.graph_results = [snippet] + merged_results.graph_results
                else:  # Default to embedding for backward compatibility
                    merged_results.embedding_results = [snippet] + merged_results.embedding_results
        
        return merged_results