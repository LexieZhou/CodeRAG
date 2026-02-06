"""
Synchronous orchestrator for Streamlit real-time updates.

This orchestrator breaks down the async operations into synchronous steps
that can be called one at a time, allowing UI updates between steps.
"""

import asyncio
from datetime import datetime
from ..models.query import UserQuery
from ..models.response import IterationState, SufficiencyStatus
from .main import MainOrchestrator


class SyncOrchestrator(MainOrchestrator):
    """Synchronous wrapper for real-time UI updates."""
    
    def run_step(self, coro):
        """Run an async coroutine synchronously."""
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()
    
    def process_with_updates(self, query_text: str, update_callback):
        """Process query with synchronous updates for real-time display."""
        
        user_query = UserQuery(query=query_text, timestamp=datetime.now())
        state = IterationState(max_iterations=self.max_iterations)
        current_query = user_query
        
        while state.should_continue and state.iteration_number <= state.max_iterations:
            # Update: Iteration start
            update_callback({
                "type": "iteration_start",
                "message": f"Starting iteration {state.iteration_number}"
            })
            
            # Step 1: Retrieval
            combined_results = self.run_step(
                self.retrieval_orchestrator.retrieve_parallel(
                    current_query,
                    iteration=state.iteration_number,
                    max_results=10
                )
            )
            
            update_callback({
                "type": "retrieval",
                "message": f"Retrieved {combined_results.total_snippets} unique snippets",
                "details": {
                    "ngram_count": len(combined_results.ngram_results),
                    "embedding_count": len(combined_results.embedding_results),
                    "graph_count": len(combined_results.graph_results),
                    "ngram_top": [(f"{s.file_path}:L{s.start_line}-{s.end_line}", s.relevance_score) 
                                  for s in combined_results.ngram_results[:5]] if combined_results.ngram_results else [],
                    "embedding_top": [(f"{s.file_path}:L{s.start_line}-{s.end_line}", s.relevance_score)
                                      for s in combined_results.embedding_results[:5]] if combined_results.embedding_results else [],
                    "graph_top": [(f"{s.file_path}:L{s.start_line}-{s.end_line}", s.relevance_score)
                                  for s in combined_results.graph_results[:5]] if combined_results.graph_results else []
                }
            })
            
            # Step 2: Rerank
            if state.iteration_number == 1:
                snippets_to_rerank = combined_results
            else:
                combined_results = self._merge_with_previous_top_k(
                    state.current_top_k_snippets,
                    combined_results
                )
                snippets_to_rerank = combined_results
            
            reranked = self.run_step(
                self.reranking_agent.rerank(
                    user_query, 
                    snippets_to_rerank,
                    predicted_code=state.predicted_code if self.code_completion and state.iteration_number > 1 else None,
                    code_completion=self.code_completion
                )
            )
            
            state.current_top_k_snippets = reranked.ranked_snippets
            
            # Prepare top snippets with retrieval method
            top_snippets_with_method = []
            for s in reranked.ranked_snippets[:10]:
                # Determine the retrieval method
                if hasattr(s, 'retrieval_strategy') and s.retrieval_strategy:
                    # retrieval_strategy might be a string or enum
                    if isinstance(s.retrieval_strategy, str):
                        method = s.retrieval_strategy
                    else:
                        method = s.retrieval_strategy.value  # Convert enum to string
                else:
                    # Fallback
                    method = "unknown"
                    
                top_snippets_with_method.append((
                    f"{s.file_path}:L{s.start_line}-{s.end_line}",
                    s.relevance_score,
                    method
                ))
            
            update_callback({
                "type": "reranking",
                "message": f"Reranked to top-{len(reranked.ranked_snippets)} snippets",
                "details": {
                    "top_k": len(reranked.ranked_snippets),
                    "top_snippets": top_snippets_with_method
                }
            })
            
            # Step 3: Check sufficiency
            sufficiency = self.run_step(
                self.sufficiency_evaluator.evaluate(
                    user_query,
                    reranked,
                    iteration=state.iteration_number,
                    max_iterations=state.max_iterations
                )
            )
            state.sufficiency_history.append(sufficiency)
            
            update_callback({
                "type": "sufficiency_check",
                "message": f"Sufficiency: {sufficiency.status.value} (confidence: {sufficiency.confidence}/5)",
                "details": {
                    "status": sufficiency.status.value,
                    "confidence": sufficiency.confidence,
                    "explanation": sufficiency.explanation
                }
            })
            
            # Decide whether to continue
            if sufficiency.status == SufficiencyStatus.SUFFICIENT:
                state.should_continue = False
                break
            elif not sufficiency.should_iterate:
                state.should_continue = False
                break
            else:
                # Refine query
                if self.code_completion and state.iteration_number == 1:
                    temp_response = self.run_step(
                        self.response_generator.generate(user_query, state)
                    )
                    state.predicted_code = temp_response.answer
                
                refined_query = self.run_step(
                    self.query_refinement.refine(
                        user_query,
                        reranked,
                        sufficiency,
                        state.iteration_number + 1,
                        predicted_code=state.predicted_code if self.code_completion else None
                    )
                )
                current_query = refined_query
                
                update_callback({
                    "type": "query_refinement",
                    "message": f"Refined queries for iteration {state.iteration_number + 1}",
                    "details": {
                        "ngram_query": refined_query.ngram_refined_query,
                        "embedding_query": refined_query.embedding_refined_query,
                        "graph_query": refined_query.graph_refined_query
                    }
                })
                
                state.iteration_number += 1
        
        # Generate final response
        update_callback({
            "type": "response_generation",
            "message": "Generating final answer..."
        })
        
        final_response = self.run_step(
            self.response_generator.generate(user_query, state)
        )
        
        return final_response