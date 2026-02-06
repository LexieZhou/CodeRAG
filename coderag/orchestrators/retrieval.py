"""
Retrieval orchestrator for parallel agent execution.

Implements:
- Parallel execution of NGram, Embedding, and Graph agents
- Result aggregation from multiple agents
- Timeout and error handling
- Load balancing between agents
"""

import asyncio
from typing import List, Union
import uuid
from loguru import logger

from ..config.settings import Settings
from ..agents.ngram import NGramRetrievalAgent
from ..agents.embedding import EmbeddingRetrievalAgent
from ..agents.graph.graph import GraphRetrievalAgent
from ..models.query import UserQuery, RefinedQuery
from ..models.retrieval import CombinedResults, CodeSnippet
from ..utils.language_detection import detect_file_extensions


class RetrievalOrchestrator:
    """Orchestrates parallel execution of retrieval agents."""
    
    def __init__(self, repo_path: str = None):
        """Initialize retrieval agents with configuration from Settings.
        
        Args:
            repo_path: Path to repository to analyze (optional)
        """
        self.repo_path = repo_path
        self.code_completion = Settings.CODE_COMPLETION
        
        # Auto-detect file extensions
        file_extensions = detect_file_extensions(repo_path) if repo_path else ['.py']
        self.file_extensions = file_extensions
        
        self.ngram_agent = NGramRetrievalAgent(repo_path=repo_path)
        # self.ngram_agent = BM25RetrievalAgent(repo_path=repo_path)
        self.embedding_agent = EmbeddingRetrievalAgent()
        self.graph_agent = GraphRetrievalAgent(project_root=repo_path)
        
        # Initialize agents on creation
        if repo_path:
            logger.debug(f"Initializing BM25 agent for repository: {repo_path}")  # Updated log message
            self.ngram_agent.initialize()
            
            # Initialize embedding agent if collection is empty
            if self.embedding_agent.collection.count() == 0:
                logger.debug(f"Initializing Embedding agent for repository: {repo_path} with extensions: {file_extensions}")
                self.embedding_agent.index_repository(repo_path, extensions=file_extensions)
    
    async def retrieve_parallel(
        self,
        query: Union[UserQuery, RefinedQuery],
        iteration: int = 1,
        timeout: float = None,
        max_results: int = None
    ) -> CombinedResults:
        """Execute all retrieval agents in parallel and combine results."""
        
        # Use Settings defaults if not provided
        timeout = timeout or Settings.PARALLEL_TIMEOUT
        max_results = max_results or Settings.TOP_K
        
        # Ensure graph agent is connected to Neo4j (only connects once)
        if not self.graph_agent.neo4j_client:
            await self.graph_agent._connect_neo4j()
        
        ngram_buffer = int(max_results * Settings.BUFFER_MULTIPLIER)
        embedding_buffer = int(max_results * Settings.BUFFER_MULTIPLIER)
        
        tasks = [
            asyncio.create_task(self.ngram_agent.retrieve(query, ngram_buffer)),
            asyncio.create_task(self.embedding_agent.retrieve(query, embedding_buffer)),
            asyncio.create_task(self.graph_agent.retrieve(query))  # Graph agent uses its own limit
        ]
        
        # Wait for all tasks with timeout
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            # Cancel any pending tasks
            for task in tasks:
                if not task.done():
                    task.cancel()
            results = [None, None, None]
        
        # Process results
        ngram_snippets = []
        embedding_snippets = []
        graph_snippets = []
        
        if results[0] and not isinstance(results[0], Exception):
            ngram_snippets = results[0].snippets
            if ngram_snippets:
                logger.info(f"   📝 BM25/NGram: Retrieved {len(ngram_snippets)} snippets")
                self._log_top_results("BM25", ngram_snippets[:10])
        
        if results[1] and not isinstance(results[1], Exception):
            embedding_snippets = results[1].snippets
            if embedding_snippets:
                logger.info(f"   🧠 Embedding: Retrieved {len(embedding_snippets)} snippets")
                self._log_top_results("Embedding", embedding_snippets[:10])
        
        if results[2] and not isinstance(results[2], Exception):
            graph_snippets = results[2].snippets
            if graph_snippets:
                logger.info(f"   💎 Graph: Retrieved {len(graph_snippets)} snippets")
                self._log_top_results("Graph", graph_snippets[:10])
        
        # Calculate total unique snippets
        all_snippets = ngram_snippets + embedding_snippets + graph_snippets
        unique_snippets = self._deduplicate_snippets(all_snippets)
        
        return CombinedResults(
            ngram_results=ngram_snippets,
            embedding_results=embedding_snippets,
            graph_results=graph_snippets,
            total_snippets=len(unique_snippets),
            query_id=str(uuid.uuid4()),
            iteration=iteration
        )
    
    def _deduplicate_snippets(self, snippets: List[CodeSnippet]) -> List[CodeSnippet]:
        """Remove duplicate snippets based on file path and line numbers."""
        seen = set()
        unique = []
        
        for snippet in snippets:
            key = (snippet.file_path, snippet.start_line, snippet.end_line)
            if key not in seen:
                seen.add(key)
                unique.append(snippet)
        
        return unique
    
    def _log_top_snippet(self, agent_name: str, snippet: CodeSnippet):
        """Log concise info about top snippet from an agent."""
        name = snippet.qualified_name or snippet.file_path.split('/')[-1]
        logger.trace(f"         {agent_name} top: {name} ({snippet.start_line}-{snippet.end_line})")
    
    def _log_all_snippets(self, strategy_name: str, snippets: List[CodeSnippet]):
        """Log all top-k snippets from a specific strategy."""
        logger.info(f"      === {strategy_name} Top-{len(snippets)} Results ===")
        for i, snippet in enumerate(snippets, 1):
            name = snippet.qualified_name or f"{snippet.file_path}:L{snippet.start_line}-{snippet.end_line}"
            score = snippet.relevance_score
            logger.info(f"         {i:2}. [{score:.4f}] {name}")
            if snippet.file_path:
                logger.debug(f"             {snippet.file_path}:{snippet.start_line}-{snippet.end_line}")
    
    def _log_top_results(self, strategy_name: str, snippets: List[CodeSnippet]):
        """Log top results in a clean format."""
        if not snippets:
            return
        
        logger.info(f"      Top-{len(snippets)} {strategy_name} Results:")
        for i, snippet in enumerate(snippets, 1):
            name = snippet.qualified_name or f"{snippet.file_path}:L{snippet.start_line}-{snippet.end_line}"
            score = snippet.relevance_score
            # Add strategy source in parentheses
            source = strategy_name.lower().replace("bm25", "ngram")
            logger.info(f"      {i:2}. [{score:.3f}] {name} (via {source})")