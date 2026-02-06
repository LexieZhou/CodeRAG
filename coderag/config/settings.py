"""
Global settings and configuration.

This module provides centralized configuration management for CodeRAG.
All settings are hardcoded as class attributes for simplicity and performance.
"""

import httpx
from openai import AsyncOpenAI, OpenAI
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider


class CustomOpenAIProvider(OpenAIProvider):
    """Custom OpenAI provider with SSL verification disabled."""
    
    def __init__(self):
        self._client = AsyncOpenAI(
            api_key=Settings.API_KEY,
            base_url=Settings.BASE_URL,
            http_client=httpx.AsyncClient(
                verify=False,
                timeout=httpx.Timeout(
                    Settings.HTTP_TIMEOUT, 
                    connect=Settings.HTTP_CONNECT_TIMEOUT
                )
            )
        )
    
    @property
    def client(self) -> AsyncOpenAI:
        return self._client


class Settings:
    """Global settings for CodeRAG - all values hardcoded for simplicity."""
    
    # LLM Configuration
    MODEL_NAME = "gpt-4o"
    CLAUDE_MODEL_NAME = "claude-sonnet-4-20250514"
    EMBEDDING_MODEL_NAME = "embedding-bge-m3"
    API_KEY = "000d9a74f70bf4287291cfcffc27e58ec460457e5f3dd6ecf24ca2880af5d841"
    BASE_URL = "https://aiplatform.dev51.cbf.dev.paypalinc.com/cosmosai/llm/v1"
    LLM_RETRIES = 5
    HTTP_TIMEOUT = 60.0
    HTTP_CONNECT_TIMEOUT = 10.0
    
    # Neo4j Configuration
    NEO4J_URI = "bolt://localhost:7687"
    NEO4J_USERNAME = "neo4j"
    NEO4J_PASSWORD = "Lexie_neo4j02"
    NEO4J_DATABASE = "neo4j"
    
    # Reranker Configuration
    RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
    RERANKER_DEVICE = "cpu"
    RERANKER_USE_FLASH_ATTENTION = False
    RERANKER_DIVERSITY_WEIGHT = 0.3
    RERANKER_USE_MMR = True
    RERANKER_TOP_K = 10
    RERANKER_MAX_TOKEN_LENGTH = 8192
    RERANKER_THREAD_WORKERS = 4
    
    # Retrieval Configuration
    MAX_ITERATIONS = 3
    WINDOW_SIZE = 50
    SLICE_SIZE = 10
    USE_AST_WINDOWS = True
    TOP_K = 10
    PARALLEL_TIMEOUT = 30.0
    BUFFER_MULTIPLIER = 2
    RESPONSE_SNIPPET_LIMIT = 5
    CODE_COMPLETION = False
    
    # Embedding Configuration
    EMBEDDING_MODEL = "BAAI/bge-m3"
    EMBEDDING_DEVICE = "cpu"
    CHROMA_PERSIST_DIR = "./data/chroma_embeddings"
    EMBEDDING_COLLECTION_NAME = "code_embeddings"
    
    # NGram Configuration
    NGRAM_BATCH_SIZE = 100
    NGRAM_SEARCH_BUFFER_MULTIPLIER = 2
    
    # Similarity Configuration
    SEMANTIC_WEIGHT = 0.85
    PATH_WEIGHT = 0.15
    
    # Path Configuration
    REPO_PATH = None
    DATA_DIR = "data"
    CACHE_DIR = ".cache"
    
    @classmethod
    def create_pydantic_agent(cls, output_type, instructions: str):
        """Create a Pydantic AI agent with custom model."""
        provider = CustomOpenAIProvider()
        
        model = OpenAIModel(
            cls.MODEL_NAME,
            provider=provider
        )
        
        return Agent(
            model=model,
            output_type=output_type,
            instructions=instructions,
            retries=cls.LLM_RETRIES
        )
    
    @classmethod
    def create_embedding_client(cls) -> OpenAI:
        """Create an OpenAI client for embeddings."""
        return OpenAI(
            api_key=cls.API_KEY,
            base_url=cls.BASE_URL,
            http_client=httpx.Client(
                verify=False,
                timeout=httpx.Timeout(cls.HTTP_TIMEOUT, connect=cls.HTTP_CONNECT_TIMEOUT)
            )
        )
    
    @classmethod
    def create_claude_agent(cls, output_type, instructions: str):
        """Create a Pydantic AI agent with Claude model."""
        from anthropic import AsyncAnthropic
        from pydantic_ai.providers.anthropic import AnthropicProvider
        from pydantic_ai.models.anthropic import AnthropicModel
        
        custom_client = AsyncAnthropic(
            api_key=cls.API_KEY,
            base_url=cls.BASE_URL,
            http_client=httpx.AsyncClient(
                verify=False,
                timeout=httpx.Timeout(cls.HTTP_TIMEOUT, connect=cls.HTTP_CONNECT_TIMEOUT)
            )
        )
        
        provider = AnthropicProvider(anthropic_client=custom_client)
        model = AnthropicModel(cls.CLAUDE_MODEL_NAME, provider=provider)
        
        return Agent(
            model=model,
            output_type=output_type,
            instructions=instructions,
            retries=cls.LLM_RETRIES
        )