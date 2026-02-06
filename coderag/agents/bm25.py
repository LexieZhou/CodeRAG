"""
BM25-based retrieval agent.

Implements:
- Code windowing with sliding windows or AST-based chunking
- BM25 ranking using llama-index (handles tokenization internally)
- Caching for performance
- Compatible with NGram agent framework
"""

from typing import List, Tuple, Union, Literal, Optional
import os
import pickle
from pathlib import Path
from loguru import logger
import hashlib
import tiktoken
from rank_bm25 import BM25Okapi

from ..models.query import UserQuery, RefinedQuery
from ..models.retrieval import RetrievalResult, RetrievalStrategy, CodeSnippet
from ..utils.windows import RepoWindowMaker, CodeWindow as BaseCodeWindow
from ..utils.ast_windows_llama import RepoASTChunker, ASTCodeWindow
from .base import RetrievalAgent


class CodexTokenizer:
    """Code-specific tokenizer using tiktoken's p50k_base encoding."""
    
    def __init__(self):
        import ssl
        import urllib3
        ssl._create_default_https_context = ssl._create_unverified_context
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self.tokenizer = tiktoken.get_encoding("p50k_base")
    
    def tokenize(self, text):
        """Tokenize text into token IDs."""
        return self.tokenizer.encode_ordinary(text)
    
    def decode(self, token_ids):
        """Decode token IDs back to text."""
        return self.tokenizer.decode(token_ids)
    
    @property
    def name(self):
        return "codex"


class SimpleTokenizer:
    """Simple whitespace-based tokenizer (default for BM25)."""
    
    def tokenize(self, text):
        """Tokenize text by simple word splitting."""
        return text.lower().split()
    
    @property
    def name(self):
        return "simple"


class BM25RetrievalAgent(RetrievalAgent):
    """Agent for BM25-based text retrieval with sliding windows."""
    
    def __init__(
        self,
        repo_path: str = None,
        window_size: int = 50,
        slice_size: int = 10,
        use_ast_windows: bool = False,
        tokenizer: Literal["simple", "codex"] = "simple"
    ):
        super().__init__("BM25Agent", RetrievalStrategy.NGRAM)  # Use NGRAM strategy for compatibility
        self.repo_path = repo_path or os.getcwd()
        self.window_size = window_size
        self.slice_size = slice_size
        self.use_ast_windows = use_ast_windows
        self.windows = None
        self.bm25 = None  # BM25Okapi instance
        self.tokenized_corpus = None  # Tokenized windows for BM25
        
        # Initialize tokenizer based on choice
        if tokenizer == "codex":
            self.tokenizer = CodexTokenizer()
            self.tokenizer_name = "codex"
        else:  # default to simple
            self.tokenizer = SimpleTokenizer()
            self.tokenizer_name = "simple"
            
        self.cache_path = Path(".coderag_cache") / "bm25"
        self.cache_path.mkdir(parents=True, exist_ok=True)
        
    def initialize(self, force_rebuild: bool = False):
        """Initialize the agent by building or loading BM25 index."""
        # Include repo path hash, window type, and tokenizer type in cache key
        repo_hash = hashlib.md5(self.repo_path.encode()).hexdigest()[:8]
        window_type = "ast" if self.use_ast_windows else "line"
        cache_file = self.cache_path / f"windows_{repo_hash}_{window_type}_{self.window_size}_{self.slice_size}_{self.tokenizer_name}.pkl"
        
        if not force_rebuild and cache_file.exists():
            logger.info(f"Loading cached windows from {cache_file}")
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
                self.windows = cache_data['windows']
                self.tokenized_corpus = cache_data.get('tokenized_corpus')
        else:
            logger.info(f"Building repository windows using {window_type}-based approach...")
            
            if self.use_ast_windows:
                maker = RepoASTChunker(self.repo_path, self.window_size, self.slice_size)
            else:
                maker = RepoWindowMaker(self.repo_path, self.window_size, self.slice_size)
                
            self.windows = maker.build_windows()
            
            # Tokenize all windows using selected tokenizer
            logger.info(f"Tokenizing windows with {self.tokenizer_name} tokenizer...")
            self.tokenized_corpus = []
            for window in self.windows:
                tokens = self.tokenizer.tokenize(window.content)
                self.tokenized_corpus.append(tokens)
            
            # Cache for future use
            cache_data = {
                'windows': self.windows,
                'tokenized_corpus': self.tokenized_corpus
            }
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            logger.debug(f"Cached windows and tokenized corpus to {cache_file}")
        
        # If tokenized_corpus wasn't in cache (old cache format), tokenize now
        if self.tokenized_corpus is None:
            logger.info("Tokenizing corpus (not found in cache)...")
            self.tokenized_corpus = []
            for window in self.windows:
                tokens = self.tokenizer.tokenize(window.content)
                self.tokenized_corpus.append(tokens)
        
        # Create BM25 index with tokenized corpus
        logger.info(f"Building BM25 index with {self.tokenizer_name} tokenizer...")
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        logger.success(f"BM25Agent initialized with {len(self.windows)} windows using {self.tokenizer_name} tokenizer")
        
    async def retrieve(
        self,
        query: Union[UserQuery, RefinedQuery],
        max_results: int = 10
    ) -> RetrievalResult:
        """Retrieve using BM25 ranking with sliding windows."""
        
        # Initialize if not already done
        if self.bm25 is None:
            self.initialize()
        
        # Extract query text using base class method
        query_text = self.extract_query_text(query)
        
        # Tokenize query using selected tokenizer
        query_tokens = self.tokenizer.tokenize(query_text)
        
        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices and scores
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:max_results]
        top_scores = scores[top_indices]
        
        # Filter out zero scores
        non_zero_mask = top_scores > 0
        top_indices = top_indices[non_zero_mask]
        top_scores = top_scores[non_zero_mask]
        
        logger.debug(f"BM25 search with {self.tokenizer_name} tokenizer found {len(top_indices)} results")
        if len(top_indices) > 0:
            logger.trace(f"   Top score: {top_scores[0]:.3f}")
            
        # Convert to CodeSnippets
        snippets = []
        # Normalize scores - BM25 scores can be > 1, so we normalize by max score
        max_score = max(top_scores) if len(top_scores) > 0 else 1.0
        
        for idx, score in zip(top_indices, top_scores):
            window = self.windows[idx]
            
            # Normalize score to [0, 1]
            normalized_score = min(1.0, score / max_score) if max_score > 0 else 0.0
            
            snippet = CodeSnippet(
                qualified_name=None,  # BM25 doesn't work with qualified names
                source_code=window.content,
                file_path=window.file_path,
                start_line=window.start_line,
                end_line=window.end_line,
                language=window.language,
                relevance_score=normalized_score,
                metadata={
                    "window_size": window.window_size,
                    "slice_size": window.slice_size,
                    "strategy": f"bm25_{self.tokenizer_name}",
                    "raw_bm25_score": float(score),
                    "tokenizer": self.tokenizer_name
                }
            )
            snippets.append(snippet)
            
        logger.debug(f"BM25 with {self.tokenizer_name} tokenizer returning {len(snippets)} snippets")
        
        # Create result
        result = RetrievalResult(
            strategy=self.strategy,
            snippets=snippets,
            query_used=query_text,
            metadata={
                "agent_name": self.name,
                "algorithm": "BM25",
                "tokenizer": self.tokenizer_name,
                "window_size": self.window_size,
                "slice_size": self.slice_size,
                "window_type": "ast" if self.use_ast_windows else "line",
                "total_windows": len(self.windows) if self.windows else 0,
                "top_k": max_results
            }
        )
        
        return result