"""
Embedding-based semantic retrieval agent.

Implements:
- Semantic similarity search using embeddings
- Integration with ChromaDB vector store
- Window-based code chunking
- Sentence transformer embeddings
"""

from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from ..config.settings import Settings
from tqdm import tqdm
from loguru import logger
import torch
import gc

from ..models.query import UserQuery, RefinedQuery
from ..models.retrieval import RetrievalResult, RetrievalStrategy, CodeSnippet
from ..utils.windows import RepoWindowMaker, CodeWindow
from ..utils.ast_windows_llama import RepoASTChunker, ASTCodeWindow
from .base import RetrievalAgent


class EmbeddingRetrievalAgent(RetrievalAgent):
    """Agent for embedding-based semantic search with window-based chunking."""
    
    def __init__(self):
        super().__init__("EmbeddingAgent", RetrievalStrategy.EMBEDDING)
        
        # Load all configuration from Settings
        self.embedding_model_name = Settings.EMBEDDING_MODEL
        self.window_size = Settings.WINDOW_SIZE
        self.slice_size = Settings.SLICE_SIZE
        self.use_ast_windows = Settings.USE_AST_WINDOWS
        
        # Initialize sentence transformer using Settings device
        device = Settings.EMBEDDING_DEVICE  # Force CPU to avoid MPS memory accumulation
        self.encoder = SentenceTransformer(self.embedding_model_name, device=device)
        
        # Initialize ChromaDB from Settings
        self.chroma_persist_dir = Settings.CHROMA_PERSIST_DIR
        # Include window type in collection name to separate AST and line-based embeddings
        window_type_suffix = "_ast" if self.use_ast_windows else "_line"
        self.collection_name = Settings.EMBEDDING_COLLECTION_NAME + window_type_suffix
        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
    
    def convert_windows_to_dicts(self, windows: List[Union[CodeWindow, ASTCodeWindow]]) -> List[Dict[str, Any]]:
        """
        Convert CodeWindow or ASTCodeWindow objects to dictionary format for ChromaDB.
        
        Args:
            windows: List of CodeWindow or ASTCodeWindow objects
            
        Returns:
            List of window dictionaries with text and metadata
        """
        return [window.to_dict() for window in windows]
    
    def index_repository(self, repo_path: str, extensions: List[str] = ['.py']) -> int:
        """
        Index all code files in a repository with progress tracking.
        
        Args:
            repo_path: Path to the repository
            extensions: List of file extensions to index
            
        Returns:
            Number of chunks indexed
        """
        import time
        start_time = time.time()
        
        repo_path = Path(repo_path)
        
        # Scan for files
        logger.debug(f"Scanning for {', '.join(extensions)} files in {repo_path}")
        files_to_process = []
        for ext in extensions:
            for file_path in repo_path.rglob(f'*{ext}'):
                # Skip hidden directories and __pycache__
                if any(part.startswith('.') for part in file_path.parts):
                    continue
                if '__pycache__' in str(file_path):
                    continue
                files_to_process.append(file_path)
        
        if not files_to_process:
            logger.warning(f"No {extensions} files found in {repo_path}")
            return 0
        logger.info(f"Indexing {len(files_to_process)} files from {repo_path.name}")
        
        # Choose window maker based on configuration
        if self.use_ast_windows:
            # Use AST-based chunking with LlamaIndex
            # window_size and slice_size now directly represent lines
            window_maker = RepoASTChunker(
                repo_path=str(repo_path),
                window_size=self.window_size,
                slice_size=self.slice_size
            )
            window_type = "AST"
        else:
            # Use traditional line-based windows
            window_maker = RepoWindowMaker(
                repo_path=str(repo_path),
                window_size=self.window_size,
                slice_size=self.slice_size
            )
            window_type = "line"
        
        logger.info(f"Using {window_type}-based windowing strategy")
        code_windows = window_maker.build_windows()
        logger.debug(f"Created {len(code_windows)} windows")
        unique_code_windows = window_maker.deduplicate_by_content(code_windows)
        unique_windows = self.convert_windows_to_dicts(unique_code_windows)
        
        if not unique_windows:
            logger.warning("No windows to index after deduplication")
            return 0
        
        logger.debug(f"Deduplicated to {len(unique_windows)} unique windows")

        # Prepare metadata
        texts = [w['text'] for w in unique_windows]
        metadatas = []
        ids = []
        
        for i, window in enumerate(unique_windows):
            # Flatten metadata for ChromaDB
            flat_metadata = {
                'file_path': window['metadata']['file_path'],
                'start_line': window['metadata']['start_line'],
                'end_line': window['metadata']['end_line'],
                'window_size': window['metadata']['window_size'],
                'slice_size': window['metadata']['slice_size'],
                'language': window['metadata'].get('language', 'unknown')
            }
            
            # Add duplicate locations if any
            if 'duplicate_locations' in window['metadata']:
                flat_metadata['duplicate_count'] = len(window['metadata']['duplicate_locations'])
            
            metadatas.append(flat_metadata)
            ids.append(f"chunk_{i}")
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks with {self.embedding_model_name}")
        batch_size = 32
        embeddings = []
        
        with tqdm(total=len(texts), desc="Encoding chunks", unit="chunk") as pbar:
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_embeddings = self.encoder.encode(batch_texts, show_progress_bar=False).tolist()
                embeddings.extend(batch_embeddings)
                pbar.update(len(batch_texts))
        
        # Store in ChromaDB
        logger.debug(f"Storing in ChromaDB collection: {self.collection_name}")
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        elapsed_time = time.time() - start_time
        logger.success(f"Indexed {len(texts)} chunks in {elapsed_time:.1f}s ({len(texts)/elapsed_time:.0f} chunks/sec)")
        
        return len(texts)
    
    def clear_index(self):
        """Clear the ChromaDB collection."""
        try:
            self.chroma_client.delete_collection(self.collection_name)
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Cleared collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
    
    async def retrieve(
        self,
        query: Union[UserQuery, RefinedQuery],
        max_results: int = 10
    ) -> RetrievalResult:
        """
        Retrieve using semantic embeddings.
        
        Args:
            query: User or refined query
            max_results: Maximum number of results to return
            
        Returns:
            RetrievalResult with retrieved code snippets
        """
        # Use base class method to get the appropriate query text for Embedding strategy
        query_text = self.extract_query_text(query)
        
        # Generate query embedding
        logger.debug(f"Generating embedding for query: {query_text[:50]}...")
        query_embedding = self.encoder.encode(query_text).tolist()
        
        # Search in ChromaDB
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(max_results * 2, 100),  # Get more for filtering
                include=['documents', 'metadatas', 'distances']
            )
            
            if not results['documents'][0]:
                logger.debug("Embedding search returned no results")
                return RetrievalResult(
                    strategy=self.strategy,
                    query_used=query_text,
                    snippets=[],
                    metadata={
                        "embedding_model": self.embedding_model_name,
                        "window_size": self.window_size,
                        "slice_size": self.slice_size
                    }
                )
            
            # Convert results to CodeSnippets
            snippets = []
            seen_chunks = set()  # Track unique chunks
            
            for doc, metadata, distance in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            ):
                # Convert cosine distance to similarity score
                similarity = 1 - distance
                
                # Create unique key for deduplication
                chunk_key = (
                    metadata['file_path'],
                    metadata['start_line'],
                    metadata['end_line']
                )
                
                if chunk_key in seen_chunks:
                    continue
                seen_chunks.add(chunk_key)
                
                # Create CodeSnippet
                snippet = CodeSnippet(
                    file_path=metadata['file_path'],
                    start_line=metadata['start_line'],
                    end_line=metadata['end_line'],
                    source_code=doc,  # Changed from 'content' to 'source_code'
                    relevance_score=float(similarity),
                    qualified_name=f"{metadata['file_path']}:L{metadata.get('start_line', 1)} - {metadata.get('end_line', 1)}",
                    language=metadata.get('language', 'python'),
                    metadata={
                        "window_size": metadata['window_size'],
                        "slice_size": metadata['slice_size'],
                        "target_line": metadata.get('start_line', 1),
                        "distance": float(distance)
                    }
                )
                snippets.append(snippet)
                
                if len(snippets) >= max_results:
                    break
            
            # Sort by relevance score (highest first)
            snippets.sort(key=lambda x: x.relevance_score, reverse=True)
            logger.debug(f"Embedding retrieved {len(snippets)} snippets")
            if snippets:
                logger.trace(f"   Top similarity: {snippets[0].relevance_score:.3f}")
            
            return RetrievalResult(
                strategy=self.strategy,
                query_used=query_text,
                snippets=snippets,
                metadata={
                    "embedding_model": self.embedding_model_name,
                    "window_size": self.window_size,
                    "slice_size": self.slice_size,
                    "total_chunks_in_db": self.collection.count(),
                    "chunks_retrieved": len(snippets)
                }
            )
            
        except Exception as e:
            logger.error(f"Error during embedding retrieval: {e}")
            # Return empty result on error
            return RetrievalResult(
                strategy=self.strategy,
                query_used=query_text,
                snippets=[],
                metadata={
                    "error": str(e),
                    "embedding_model": self.embedding_model_name
                }
            )
