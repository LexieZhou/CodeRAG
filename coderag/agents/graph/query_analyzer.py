"""
Query analyzer for understanding user intent and generating focused text queries.
"""

from typing import List
from pathlib import Path
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from loguru import logger

from coderag.models.query import QueryIntent
from coderag.config.settings import Settings, CustomOpenAIProvider
from coderag.utils.language_detection import detect_primary_language


class QueryAnalyzer:
    """Analyzes user queries to generate focused text queries for code search."""
    
    def __init__(self, project_root: str = None):
        """Initialize the query analyzer with Pydantic AI agent."""
        primary_language = detect_primary_language(project_root)
        base_prompts_dir = Path(__file__).parent / "prompts"
        self.prompts_dir = base_prompts_dir / primary_language if (base_prompts_dir / primary_language).exists() else base_prompts_dir / "python"
        
        # Load the prompts (needed for remote service calls)
        self.system_prompt_primary = self._load_prompt("system_prompt_primary.txt")
        
        # Create Pydantic AI agent for intent analysis (kept for fallback)
        provider = CustomOpenAIProvider()
        model = OpenAIModel(Settings.MODEL_NAME, provider=provider)
        
        self.intent_agent = Agent(
            model=model,
            output_type=QueryIntent,
            instructions=self.system_prompt_primary,
            retries=3
        )
    
    def _load_prompt(self, filename: str) -> str:
        """Load a prompt template from file."""
        prompt_path = self.prompts_dir / filename
        if prompt_path.exists():
            return prompt_path.read_text()
        else:
            logger.error(f"Prompt file {filename} not found in {self.prompts_dir}")
            return ''
    
    async def analyze(self, user_query: str) -> QueryIntent:
        """
        Analyze user query to extract intent and generate focused text queries.
        
        Args:
            user_query: The user's original query
            
        Returns:
            QueryIntent with analysis and text queries
        """
        logger.debug(f"Analyzing query: {user_query[:100]}...")
        
        try:
            # Load the start prompt template
            start_prompt_template = self._load_prompt("start_prompt_primary.txt")
            start_prompt = start_prompt_template.replace("{{user_query}}", user_query)
            
            # Call remote LLM service (import here for lazy loading)
            from agentAnalysis.coderag_instrumented.llm_service import query_analyzer_llm
            from agentAnalysis.coderag_instrumented.models.llm_models import QueryAnalyzerRequest
            
            request = QueryAnalyzerRequest(
                user_query=user_query,
                start_prompt=start_prompt,
                system_prompt=self.system_prompt_primary
            )
            intent = await query_analyzer_llm(request)
            
            logger.debug(f"Analysis: {intent.analysis}")
            logger.debug(f"Generated {len(intent.text_queries)} text queries")
            
            return intent
            
        except Exception as e:
            logger.error(f"Error analyzing query: {e}")
            # Return fallback intent
            return QueryIntent(
                analysis="Unable to fully analyze query, using direct search.",
                text_queries=[user_query]  # Use original query as fallback
            )