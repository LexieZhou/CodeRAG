"""
Qwen-based reranking agent for result optimization.

Implements:
- Qwen3-Reranker model for code search relevance scoring
- Score-based result reranking with yes/no judgment
- Result deduplication
- Top-k selection based on reranked scores
"""

from typing import List, Union, Tuple, Set, Dict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from loguru import logger
import asyncio
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sentence_transformers import SentenceTransformer
import os

from ..config.settings import Settings

from ..utils.beautiful_logger import log_section
from ..models.query import UserQuery, RefinedQuery
from ..models.retrieval import CombinedResults, CodeSnippet
from ..models.response import RerankResult


class QwenReranker:
    """Agent for reranking and optimizing retrieval results using Qwen3-Reranker."""
    
    def __init__(self, repo_path: str = None):
        """
        Initialize the Qwen reranking agent using Settings.
        
        Args:
            repo_path: Path to the repository root (optional)
        """
        # Load all configuration from Settings
        self.top_k = Settings.RERANKER_TOP_K
        self.repo_path = repo_path
        self.model_name = Settings.RERANKER_MODEL
        
        # Diversity parameters from Settings
        self.diversity_weight = Settings.RERANKER_DIVERSITY_WEIGHT
        self.use_mmr = Settings.RERANKER_USE_MMR
        
        # Use device from Settings
        self.device = Settings.RERANKER_DEVICE
            
        logger.info(f"Loading Qwen reranker model: {self.model_name} on {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side='left')
        
        if Settings.RERANKER_USE_FLASH_ATTENTION and self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                attn_implementation="flash_attention_2"
            ).cuda().eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name).eval()
            if self.device == "cuda":
                self.model = self.model.cuda()
        
        # Setup token IDs for yes/no judgment
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = Settings.RERANKER_MAX_TOKEN_LENGTH
        
        # Setup prompt prefix and suffix
        self.prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        
        # Thread pool for parallel scoring
        self.executor = ThreadPoolExecutor(max_workers=Settings.RERANKER_THREAD_WORKERS)
        
        # Initialize embedding model for semantic similarity (lazy loading)
        self._embed_model = None
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._similarity_cache: Dict[tuple, float] = {}
        
        logger.info(f"Qwen reranker initialized successfully")
        if self.use_mmr:
            logger.info(f"   MMR enabled with diversity_weight={self.diversity_weight}")
    
    def _compute_similarity(self, snippet1: CodeSnippet, snippet2: CodeSnippet) -> float:
        """
        Compute semantic similarity between two code snippets using embeddings.
        
        Args:
            snippet1: First code snippet
            snippet2: Second code snippet
            
        Returns:
            Similarity score between 0 and 1
        """
        # Create cache key (ensure symmetry)
        cache_key = tuple(sorted([
            (snippet1.file_path, snippet1.start_line, snippet1.end_line),
            (snippet2.file_path, snippet2.start_line, snippet2.end_line)
        ]))
        
        # Check cache first
        if cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]
        
        # 1. Compute semantic similarity using embeddings
        emb1 = self._get_embedding(snippet1.source_code)
        emb2 = self._get_embedding(snippet2.source_code)
        
        # Cosine similarity
        semantic_sim = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
        
        # 2. Compute path similarity (based on directory structure)
        path_sim = self._compute_path_similarity(snippet1.file_path, snippet2.file_path)
        
        # 3. Combined similarity with semantic similarity as the dominant factor
        similarity = (
            0.85 * semantic_sim +    # Content semantics dominates
            0.15 * path_sim          # Path structure provides context
        )
        
        # Cache the result
        self._similarity_cache[cache_key] = similarity
        
        return similarity
    
    def _get_embedding(self, code: str) -> np.ndarray:
        """
        Get embedding vector for a code snippet.
        Uses caching to avoid recomputing embeddings.
        
        Args:
            code: Source code text
            
        Returns:
            Embedding vector as numpy array
        """
        # Check cache first
        if code in self._embedding_cache:
            return self._embedding_cache[code]
        
        # Initialize embedding model on first use (lazy loading)
        if self._embed_model is None:
            # Use same model as EmbeddingRetrievalAgent for consistency
            model_name = os.getenv('CODE_EMBED_MODEL', 'BAAI/bge-m3')
            logger.info(f"   Loading embedding model for MMR similarity: {model_name}")
            
            # Force CPU to avoid MPS memory issues (same as embedding.py)
            device = 'cpu'
            self._embed_model = SentenceTransformer(model_name, device=device)
            logger.debug(f"   Embedding model loaded on {device}")
        
        # Generate embedding (convert to numpy for consistency)
        embedding = self._embed_model.encode(code, show_progress_bar=False, convert_to_numpy=True)
        
        # Cache it
        self._embedding_cache[code] = embedding
        
        return embedding
    
    def _compute_path_similarity(self, path1: str, path2: str) -> float:
        """
        Compute similarity between two file paths based on directory structure.
        
        Args:
            path1: First file path
            path2: Second file path
            
        Returns:
            Similarity score between 0 and 1
        """
        # Split paths into components
        parts1 = path1.split('/')
        parts2 = path2.split('/')
        
        # Count common prefix length
        common_prefix = 0
        for p1, p2 in zip(parts1, parts2):
            if p1 == p2:
                common_prefix += 1
            else:
                break
        
        # Calculate similarity as ratio of common parts
        max_len = max(len(parts1), len(parts2))
        if max_len == 0:
            return 1.0
        
        # Give more weight to deeper common paths
        path_sim = common_prefix / max_len
        
        # Bonus if in same directory (immediate parent)
        if len(parts1) > 1 and len(parts2) > 1:
            if parts1[:-1] == parts2[:-1]:  # Same directory
                path_sim = min(1.0, path_sim + 0.2)
        
        return path_sim
    
    def _mmr_select(
        self, 
        snippets: List[CodeSnippet], 
        scores: List[float], 
        top_k: int
    ) -> Tuple[List[CodeSnippet], List[float]]:
        """
        Select diverse snippets using Maximal Marginal Relevance (MMR).
        
        Args:
            snippets: List of code snippets
            scores: Relevance scores for each snippet
            top_k: Number of snippets to select
            
        Returns:
            Tuple of (selected snippets, their scores)
        """
        if not snippets:
            return [], []
        
        selected_indices: Set[int] = set()
        selected_snippets: List[CodeSnippet] = []
        selected_scores: List[float] = []
        normalized_scores = np.array(scores)
        
        # Log score distribution for debugging
        logger.trace(f"      Score distribution: min={normalized_scores.min():.3f}, "
                    f"max={normalized_scores.max():.3f}, mean={normalized_scores.mean():.3f}")
        
        # Iteratively select snippets
        for _ in range(min(top_k, len(snippets))):
            best_idx = -1
            best_mmr_score = -float('inf')
            
            for i, (snippet, rel_score) in enumerate(zip(snippets, normalized_scores)):
                if i in selected_indices:
                    continue
                
                # Calculate MMR score
                if not selected_snippets:
                    mmr_score = rel_score
                else:
                    # Calculate max similarity to already selected snippets
                    max_sim = max(
                        self._compute_similarity(snippet, selected)
                        for selected in selected_snippets
                    )
                    
                    # MMR formula: λ * relevance - (1-λ) * max_similarity
                    mmr_score = (1 - self.diversity_weight) * rel_score - self.diversity_weight * max_sim
                
                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_idx = i
            
            # Add best snippet if found
            if best_idx >= 0:
                selected_indices.add(best_idx)
                selected_snippets.append(snippets[best_idx])
                selected_scores.append(scores[best_idx])  # Use original scores
                
                logger.trace(f"      MMR selected: {snippets[best_idx].qualified_name or snippets[best_idx].file_path} "
                           f"(score={scores[best_idx]:.3f}, mmr={best_mmr_score:.3f})")
            else:
                break
        
        # Log diversity metrics
        if selected_snippets:
            unique_files = len(set(s.file_path for s in selected_snippets))
            avg_snippets_per_file = len(selected_snippets) / unique_files if unique_files > 0 else 0
            logger.debug(f"   Diversity metrics: {unique_files} unique files, "
                        f"{avg_snippets_per_file:.1f} avg snippets/file")
        
        return selected_snippets, selected_scores
    
    async def rerank(
        self,
        query: Union[UserQuery, RefinedQuery],
        combined_results: CombinedResults,
        predicted_code: str = None,
        code_completion: bool = False
    ) -> RerankResult:
        """
        Rerank combined results from all retrieval agents using Qwen reranker.
        
        Args:
            query: The user query (original or refined)
            combined_results: Combined results from all retrieval strategies
            predicted_code: Predicted code from previous iteration (for code completion)
            code_completion: Whether this is a code completion task
            
        Returns:
            RerankResult with top-k reranked snippets
        """
        
        # Extract the query text
        if isinstance(query, UserQuery):
            query_text = query.query
        elif isinstance(query, RefinedQuery):
            query_text = query.original_query
        else:
            query_text = str(query)
        
        # For code completion iteration 2+, build integrated query window
        if code_completion and predicted_code:
            from ..agents.query_window_builder import build_reranking_query_window
            
            line_no = query.metadata.get('lineno')
            file_path = query.metadata.get('file_path')
            context_start_lineno = query.metadata.get('context_start_lineno', 0)

            query_window = build_reranking_query_window(
                predicted_code=predicted_code,
                original_query=query_text,
                file_path=file_path,
                repo_path=self.repo_path,
                line_no=line_no,
                context_start_lineno=context_start_lineno,
                window_size=50
            )
            
            query_text = query_window
            logger.info(f"   Code Completion: Built integrated query window")
        
        # Collect all snippets from different strategies and tag them
        all_snippets = []
        if combined_results.ngram_results:
            for snippet in combined_results.ngram_results:
                snippet.retrieval_strategy = "ngram"
            all_snippets.extend(combined_results.ngram_results)
        if combined_results.embedding_results:
            for snippet in combined_results.embedding_results:
                snippet.retrieval_strategy = "embedding"
            all_snippets.extend(combined_results.embedding_results)
        if combined_results.graph_results:
            for snippet in combined_results.graph_results:
                snippet.retrieval_strategy = "graph"
            all_snippets.extend(combined_results.graph_results)
        
        if not all_snippets:
            logger.warning("No snippets available for reranking")
            return RerankResult(
                ranked_snippets=[],
                rerank_scores=[],
                top_k=self.top_k
            )
        
        # Remove duplicates while preserving order
        unique_snippets = self._deduplicate_snippets(all_snippets)
        logger.debug(f"   Deduplication: {len(all_snippets)} → {len(unique_snippets)} unique snippets")
        
        if not unique_snippets:
            logger.warning("No unique snippets after deduplication")
            return RerankResult(
                ranked_snippets=[],
                rerank_scores=[],
                top_k=self.top_k
            )
        
        # Score snippets using Qwen reranker
        logger.debug(f"   Qwen reranker scoring {len(unique_snippets)} snippets...")
        scores = await self._score_snippets(query_text, unique_snippets)
        
        # Create list of (snippet, score) tuples and sort by score
        snippet_scores = list(zip(unique_snippets, scores))
        snippet_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Select top-k snippets
        if self.use_mmr:
            # Pre-filter to top candidates for MMR (to reduce computation)
            mmr_candidate_pool_size = min(30, len(snippet_scores))  # Use top-30 as candidate pool
            
            # Extract top candidates for MMR
            candidate_snippets = [s for s, _ in snippet_scores[:mmr_candidate_pool_size]]
            candidate_scores = [score for _, score in snippet_scores[:mmr_candidate_pool_size]]
            
            logger.debug(f"   Pre-filtered to top-{len(candidate_snippets)} candidates for MMR")
            logger.debug(f"   Applying MMR selection (diversity_weight={self.diversity_weight})")
            
            # Apply MMR on the candidate pool
            top_snippets, top_scores = self._mmr_select(candidate_snippets, candidate_scores, self.top_k)
            
            # Update relevance scores in selected snippets
            for snippet, score in zip(top_snippets, top_scores):
                snippet.relevance_score = float(score)
        else:
            # Traditional top-k selection (backward compatible)
            
            top_snippets = []
            top_scores = []
            for snippet, score in snippet_scores[:self.top_k]:
                # Update the snippet's relevance score with the reranked score
                snippet.relevance_score = float(score)
                top_snippets.append(snippet)
                top_scores.append(float(score))
        
        if top_scores:
            logger.debug(f"   Top reranked scores: [{', '.join([f'{s:.3f}' for s in top_scores[:3]])}]")
            logger.trace(f"      Best: {top_snippets[0].qualified_name or top_snippets[0].file_path.split('/')[-1]} ({top_scores[0]:.3f})")
            
            # Add section divider before showing retrieved contexts
            log_section("Retrieved Snippets (Qwen Reranked)")
            
            # Log all top-k retrieved contexts
            logger.info(f"   📚 Top-{len(top_snippets)} Retrieved Contexts:")
            for i, (snippet, score) in enumerate(zip(top_snippets, top_scores), 1):
                name = snippet.qualified_name or f"{snippet.file_path}:L{snippet.start_line}-{snippet.end_line}"
                strategy = getattr(snippet, 'retrieval_strategy', 'unknown')
                logger.info(f"      {i:2}. [{score:.3f}] {name} (via {strategy})")
                logger.debug(f"          {snippet.file_path}:{snippet.start_line}-{snippet.end_line}")
        else:
            logger.warning("   No scores available after reranking")
        
        return RerankResult(
            ranked_snippets=top_snippets,
            rerank_scores=top_scores,
            top_k=self.top_k
        )
    
    async def _score_snippets(self, query_text: str, snippets: List[CodeSnippet]) -> List[float]:
        """
        Score snippets using the Qwen reranker model.
        
        Args:
            query_text: The query to score against
            snippets: List of code snippets to score
            
        Returns:
            List of scores for each snippet
        """
        # Create instruction for code search
        instruction = 'Given a code search query, judge whether the code snippet is relevant to the query'
        
        # Prepare pairs for scoring
        pairs = []
        for snippet in snippets:
            doc_text = self._create_document_text(snippet)
            
            # Enhance query text for README files to improve their scoring
            if 'readme' in snippet.file_path.lower():
                enhanced_query = f"{query_text} (Note: README files containing project overview and documentation are valuable for understanding the codebase)"
                formatted_input = self._format_instruction(instruction, enhanced_query, doc_text)
            else:
                formatted_input = self._format_instruction(instruction, query_text, doc_text)
            
            pairs.append(formatted_input)
        
        # Process in batches to avoid memory issues
        batch_size = 8
        all_scores = []
        
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i+batch_size]
            
            # Run scoring in executor to avoid blocking
            batch_scores = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self._batch_score,
                batch_pairs
            )
            all_scores.extend(batch_scores)
        
        # Apply penalties for test files
        adjusted_scores = []
        for snippet, score in zip(snippets, all_scores):
            path_lower = snippet.file_path.lower()
            if any(test_keyword in path_lower for test_keyword in ['test', 'tests', 'testing', '__test__', 'spec']):
                adjusted_score = score * 0.7
                logger.trace(f"   Applied test file penalty: {snippet.file_path} ({score:.3f} → {adjusted_score:.3f})")
            else:
                adjusted_score = score
            adjusted_scores.append(adjusted_score)
        
        return adjusted_scores
    
    def _batch_score(self, pairs: List[str]) -> List[float]:
        """Score a batch of query-document pairs."""
        # Process inputs
        inputs = self._process_inputs(pairs)
        
        # Compute scores
        with torch.no_grad():
            batch_scores = self.model(**inputs).logits[:, -1, :]
            true_vector = batch_scores[:, self.token_true_id]
            false_vector = batch_scores[:, self.token_false_id]
            batch_scores = torch.stack([false_vector, true_vector], dim=1)
            batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
            scores = batch_scores[:, 1].exp().tolist()
        
        return scores
    
    def _process_inputs(self, pairs: List[str]):
        """Process input pairs for the model."""
        inputs = self.tokenizer(
            pairs, 
            padding=False, 
            truncation='longest_first',
            return_attention_mask=False, 
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        
        # Add prefix and suffix tokens
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        
        # Pad inputs
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length)
        
        # Move to device
        for key in inputs:
            inputs[key] = inputs[key].to(self.device)
        
        return inputs
    
    def _format_instruction(self, instruction: str, query: str, doc: str) -> str:
        """Format the instruction, query, and document for the model."""
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction,
            query=query, 
            doc=doc
        )
        return output
    
    def _deduplicate_snippets(self, snippets: List[CodeSnippet]) -> List[CodeSnippet]:
        """
        Remove duplicate snippets based on file path and line range.
        
        Args:
            snippets: List of code snippets to deduplicate
            
        Returns:
            List of unique code snippets
        """
        seen = set()
        unique = []
        
        for snippet in snippets:
            # Create a unique key based on file path and line range
            key = (snippet.file_path, snippet.start_line, snippet.end_line)
            
            if key not in seen:
                seen.add(key)
                unique.append(snippet)
            else:
                # If we've seen this exact snippet, check if the new one has a better score
                for i, existing in enumerate(unique):
                    if (existing.file_path == snippet.file_path and 
                        existing.start_line == snippet.start_line and
                        existing.end_line == snippet.end_line):
                        if snippet.relevance_score > existing.relevance_score:
                            unique[i] = snippet
                        break
        
        return unique
    
    def _create_document_text(self, snippet: CodeSnippet) -> str:
        """
        Create a text representation of a code snippet for reranking.
        
        Args:
            snippet: Code snippet to convert to text
            
        Returns:
            Text representation of the snippet
        """
        parts = []
        
        # Add qualified name if available
        if snippet.qualified_name:
            parts.append(f"Function/Class: {snippet.qualified_name}")
        
        # Add file path for context
        parts.append(f"File: {snippet.file_path}")
        
        # Add language
        if snippet.language:
            parts.append(f"Language: {snippet.language}")
        
        # Add line range
        parts.append(f"Lines: {snippet.start_line}-{snippet.end_line}")
        
        # Add the actual code
        parts.append(f"Code:\n{snippet.source_code}")
        
        return "\n".join(parts)
    
    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)