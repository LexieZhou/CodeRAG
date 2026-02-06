"""
Base agent class with Pydantic AI integration.

Provides:
- Common agent interface
- Pydantic AI setup and configuration
- Shared utilities for all agent types
- Error handling and logging
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import asyncio
from pydantic import BaseModel
from pydantic_ai import Agent as PydanticAgent
import time

from ..models.query import UserQuery, RefinedQuery
from ..models.retrieval import CodeSnippet, RetrievalResult, RetrievalStrategy
from ..config.settings import Settings


class BaseAgent(ABC):
    """Base class for all retrieval agents."""
    
    def __init__(self, name: str, strategy: RetrievalStrategy):
        self.name = name
        self.strategy = strategy
        self.pydantic_agent: Optional[PydanticAgent] = None
        
    def extract_query_text(self, query: Union[UserQuery, RefinedQuery]) -> str:
        """
        Extract the appropriate query text based on the agent's strategy.
        
        For UserQuery: Always use the original query
        For RefinedQuery: Use the strategy-specific refined query
        """
        if isinstance(query, UserQuery):
            return query.query
        elif isinstance(query, RefinedQuery):
            # Map strategy to the appropriate refined query field
            if self.strategy == RetrievalStrategy.NGRAM:
                return query.ngram_refined_query
            elif self.strategy == RetrievalStrategy.EMBEDDING:
                return query.embedding_refined_query
            elif self.strategy == RetrievalStrategy.GRAPH:
                return query.graph_refined_query
            else:
                # Fallback to original query if strategy not recognized
                return query.original_query
        else:
            raise ValueError(f"Unsupported query type: {type(query)}")
    
    @abstractmethod
    async def retrieve(
        self, 
        query: Union[UserQuery, RefinedQuery],
        max_results: int = 10
    ) -> RetrievalResult:
        """Retrieve code snippets based on the query."""
        pass
    
    async def _measure_execution(self, coro):
        """Measure execution time of async operation."""
        start_time = time.time()
        result = await coro
        execution_time = time.time() - start_time
        return result, execution_time



class RetrievalAgent(BaseAgent):
    """Base class for retrieval-specific agents."""
    
    def __init__(self, name: str, strategy: RetrievalStrategy):
        super().__init__(name, strategy)
        # Subclasses can initialize their own Pydantic agents if needed