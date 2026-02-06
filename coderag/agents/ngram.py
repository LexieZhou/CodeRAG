"""
N-gram based retrieval agent.

Implements:
- Code windowing with sliding windows
- Bag-of-words tokenization 
- Jaccard similarity for matching
- Caching for performance
"""

from typing import List, Dict, Tuple, Union
import os
import pickle
import tiktoken
from pathlib import Path
from loguru import logger

from ..config.settings import Settings
from ..models.query import UserQuery, RefinedQuery
from ..models.retrieval import RetrievalResult, RetrievalStrategy, CodeSnippet
from ..utils.windows import RepoWindowMaker, CodeWindow as BaseCodeWindow
from ..utils.ast_windows_llama import RepoASTChunker, ASTCodeWindow
from .base import RetrievalAgent

class CodexTokenizer:
    def __init__(self):
        import ssl
        import urllib3
        ssl._create_default_https_context = ssl._create_unverified_context
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self.tokenizer = tiktoken.get_encoding("p50k_base")
    
    def tokenize(self, text):
        # return self.tokenizer.encode(text)
        return self.tokenizer.encode_ordinary(text)

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids)

class CodeWindow(BaseCodeWindow):
    """Extended CodeWindow with tokenization capabilities."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tokenized = None
        self._tokenizer = None
        
    @classmethod
    def from_base(cls, base_window: BaseCodeWindow) -> 'CodeWindow':
        """Create a CodeWindow from a BaseCodeWindow."""
        return cls(
            content=base_window.content,
            file_path=base_window.file_path,
            start_line=base_window.start_line,
            end_line=base_window.end_line,
            window_size=base_window.window_size,
            slice_size=base_window.slice_size,
            language=base_window.language,
            metadata=base_window.metadata
        )
        
    def tokenize(self) -> List[int]:
        """Tokenize the code window using CodexTokenizer."""
        if self.tokenized is None:
            if self._tokenizer is None:
                self._tokenizer = CodexTokenizer()
            # Tokenize the entire content at once using CodexTokenizer
            self.tokenized = self._tokenizer.tokenize(self.content)
        return self.tokenized


class BagOfWordsVectorizer:
    """Vectorizes code windows using bag-of-words."""
    
    def vectorize(self, windows: List[CodeWindow]) -> List[CodeWindow]:
        """Tokenize all windows with batch processing."""
        logger.debug(f"Vectorizing {len(windows)} windows using bag-of-words...")
        
        # Process in batches to avoid memory issues
        batch_size = Settings.NGRAM_BATCH_SIZE
        for i in range(0, len(windows), batch_size):
            batch = windows[i:i+batch_size]
            for window in batch:
                window.tokenize()
            
        return windows


class NGramSearchEngine:
    """Search engine using Jaccard similarity."""
    
    def __init__(self, windows: List[CodeWindow]):
        self.windows = windows
        self.search_buffer_multiplier = Settings.NGRAM_SEARCH_BUFFER_MULTIPLIER  # Retrieve multiplier from Settings
        
    @staticmethod
    def jaccard_similarity(tokens1: List[int], tokens2: List[int]) -> float:
        """Calculate Jaccard similarity between two token lists."""
        set1 = set(tokens1)
        set2 = set(tokens2)
        if not set1 and not set2:
            return 0.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        if union == 0:
            return 0.0
        return float(intersection) / union
    
    def search(self, query_tokens: List[int], top_k: int = 10) -> List[Tuple[CodeWindow, float]]:
        """Search for top-k most similar windows with buffer for filtering."""
        similarities = []
        
        for window in self.windows:
            window_tokens = window.tokenize()
            score = self.jaccard_similarity(query_tokens, window_tokens)
            if score > 0:
                similarities.append((window, score))
            
        similarities.sort(key=lambda x: x[1], reverse=True)
        buffer_size = min(len(similarities), top_k * self.search_buffer_multiplier)
        return similarities[:buffer_size]


class NGramRetrievalAgent(RetrievalAgent):
    """Agent for n-gram based text matching with sliding windows."""
    
    def __init__(self, repo_path: str = None):
        super().__init__("NGramAgent", RetrievalStrategy.NGRAM)
        self.repo_path = repo_path or os.getcwd()
        
        # Load all configuration from Settings
        self.window_size = Settings.WINDOW_SIZE
        self.slice_size = Settings.SLICE_SIZE
        self.use_ast_windows = Settings.USE_AST_WINDOWS
        self.windows = None
        self.search_engine = None
        self.cache_path = Path(".coderag_cache") / "ngram"
        self.cache_path.mkdir(parents=True, exist_ok=True)
        
    def initialize(self, force_rebuild: bool = False):
        """Initialize the agent by building or loading windows."""
        # Include repo path hash and window type in cache key to avoid conflicts
        import hashlib
        repo_hash = hashlib.md5(self.repo_path.encode()).hexdigest()[:8]
        window_type = "ast" if self.use_ast_windows else "line"
        cache_file = self.cache_path / f"windows_{repo_hash}_{window_type}_{self.window_size}_{self.slice_size}.pkl"
        
        if not force_rebuild and cache_file.exists():
            logger.info(f"Loading cached windows from {cache_file}")
            with open(cache_file, 'rb') as f:
                self.windows = pickle.load(f)
        else:
            logger.info(f"Building repository windows using {window_type}-based approach...")
            
            if self.use_ast_windows:
                maker = RepoASTChunker(self.repo_path, self.window_size, self.slice_size)
            else:
                maker = RepoWindowMaker(self.repo_path, self.window_size, self.slice_size)
            
            base_windows = maker.build_windows()
            deduplicated_windows = maker.deduplicate_by_content(base_windows)
            
            # Convert windows to tokenized windows (works for both types)
            self.windows = [CodeWindow.from_base(w) for w in deduplicated_windows]
            vectorizer = BagOfWordsVectorizer()
            self.windows = vectorizer.vectorize(self.windows)
            
            # Cache for future use
            with open(cache_file, 'wb') as f:
                pickle.dump(self.windows, f)
            logger.debug(f"Cached windows to {cache_file}")
        
        self.search_engine = NGramSearchEngine(self.windows)
        logger.success(f"NGramAgent initialized with {len(self.windows)} windows")
    
    def _extract_query_tokens(self, query: Union[UserQuery, RefinedQuery]) -> List[int]:
        """Extract tokens from the query using CodexTokenizer."""
        # Use base class method to get the appropriate query text for NGram strategy
        query_text = self.extract_query_text(query)
        
        # Use CodexTokenizer for consistent tokenization
        if not hasattr(self, '_tokenizer'):
            self._tokenizer = CodexTokenizer()
        tokens = self._tokenizer.tokenize(query_text)
        return tokens
    
    async def retrieve(
        self,
        query: Union[UserQuery, RefinedQuery],
        max_results: int = 10
    ) -> RetrievalResult:
        """Retrieve using n-gram matching with sliding windows."""
        
        # Initialize if not already done
        if self.search_engine is None:
            self.initialize()
        
        # Extract query tokens
        query_tokens = self._extract_query_tokens(query)
        
        # Perform search
        search_results = self.search_engine.search(query_tokens, max_results)
        logger.debug(f"NGram search found {len(search_results)} results")
        if search_results:
            logger.trace(f"   Top score: {search_results[0][1]:.3f}")
        
        # Convert to CodeSnippets - only take top max_results after buffer
        snippets = []
        for window, score in search_results[:max_results]:
            snippet = CodeSnippet(
                qualified_name=None,  # NGram doesn't work with qualified names
                source_code=window.content,
                file_path=window.file_path,
                start_line=window.start_line,
                end_line=window.end_line,
                language=window.language,  # Use language from window
                relevance_score=score,
                metadata={
                    "window_size": window.window_size,
                    "slice_size": window.slice_size,
                    "strategy": "ngram"
                }
            )
            snippets.append(snippet)
        
        logger.debug(f"NGram returning {len(snippets)} snippets")
        
        # Create result
        result = RetrievalResult(
            strategy=self.strategy,
            snippets=snippets,
            query_used=self.extract_query_text(query),
            metadata={
                "agent_name": self.name,
                "query_tokens": query_tokens,
                "window_size": self.window_size,
                "slice_size": self.slice_size,
                "total_windows": len(self.windows) if self.windows else 0,
                "top_k": max_results
            }
        )
        
        return result