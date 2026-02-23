"""
Graph-based retrieval agent.

This agent performs graph queries to find relevant code snippets based on
relationships and dependencies in the codebase.
"""

from typing import List, Optional, Dict, Any, Union
from pathlib import Path
from pydantic import BaseModel, Field
from loguru import logger
from codeKGbuilder.codebase_rag.services.graph_service import Neo4jIngestor

from coderag.utils.beautiful_logger import log_query, log_status

from coderag.agents.base import BaseAgent
from coderag.models.query import UserQuery, RefinedQuery
from coderag.models.retrieval import RetrievalResult, CodeSnippet, RetrievalStrategy
from coderag.config.settings import Settings
from .tools.code_retrieval import CodeRetriever
from .tools.file_reader import FileReader
from .query_analyzer import QueryAnalyzer
from coderag.utils.language_detection import detect_primary_language

class CypherQueryOutput(BaseModel):
    """Output from Cypher agent."""
    cypher_queries: List[str] = Field(..., description="List of Cypher queries to execute")
    explanation: str = Field(default="", description="Explanation of what the queries do")


class GraphRetrievalAgent(BaseAgent):
    """Agent that retrieves code using graph database queries."""
    
    def __init__(self, project_root: str = None):
        """Initialize the graph retrieval agent."""
        super().__init__(name="GraphRetrievalAgent", strategy=RetrievalStrategy.GRAPH)
        self.neo4j_client = None
        self.project_root = project_root or Settings.REPO_PATH
        
        # Detect primary language and set prompts directory accordingly
        self.primary_language = detect_primary_language(self.project_root)
        base_prompts_dir = Path(__file__).parent / "prompts"
        self.prompts_dir = base_prompts_dir / self.primary_language if (base_prompts_dir / self.primary_language).exists() else base_prompts_dir / "python"
        
        self.cypher_agent = None
        self.code_retriever = None
        self.file_reader = None
        self.query_analyzer = QueryAnalyzer(project_root=self.project_root)
        
        self._initialize_agents()
        
    def _initialize_agents(self):
        """Initialize the cypher agent with proper prompts."""
        system_prompt_cypher = self._load_prompt("system_prompt_cypher.txt")
        db_schema = self._load_prompt("schema.txt")
        self.system_prompt_cypher = system_prompt_cypher.replace('{{db_schema}}', db_schema)
        
        # Use Claude for Cypher query generation
        self.cypher_agent = Settings.create_pydantic_agent(
            output_type=CypherQueryOutput,
            instructions=self.system_prompt_cypher
        )
    
    
    def _load_prompt(self, filename: str) -> str:
        """Load a prompt template from file."""
        prompt_path = self.prompts_dir / filename
        if prompt_path.exists():
            return prompt_path.read_text()
        else:
            logger.warning(f"Prompt file not found: {prompt_path}")
            return ""
    
    async def _connect_neo4j(self):
        """Connect to Neo4j database."""
        try:
            from coderag.config.settings import Settings
            self.neo4j_client = Neo4jIngestor(
                uri=Settings.NEO4J_URI,
                username=Settings.NEO4J_USERNAME, 
                password=Settings.NEO4J_PASSWORD
            )
            self.neo4j_client.__enter__()
            logger.info("Connected to Neo4j database")
            
            # Initialize code retriever and file reader
            self.code_retriever = CodeRetriever(self.project_root, self.neo4j_client)
            self.file_reader = FileReader(self.project_root)
        except ImportError:
            logger.warning("Neo4j service not available, using mock connection")
            self.neo4j_client = None
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            self.neo4j_client = None
    
    async def _execute_cypher_query(self, query: str) -> List[Dict[str, Any]]:
        logger.trace(f"      Cypher: {query[:80]}...")
        logger.info(f"Executing Cypher query: {query}")
        """Execute a Cypher query and return results."""
        if not self.neo4j_client:
            logger.warning("Neo4j client not connected, returning empty results")
            return []
        
        try:
            # Use fetch_all method to execute query
            results = self.neo4j_client.fetch_all(query)
            logger.info(f"Cypher query returned {len(results)} results")
            return results
        except Exception as e:
            logger.error(f"Error executing Cypher query: {e}")
            return []
    
    async def _extract_code_from_node(self, node_data: Dict[str, Any]) -> Optional[CodeSnippet]:
        """Extract code snippet from a graph node using CodeRetriever or FileReader."""
        try:
            # Extract the actual node from the result dictionary
            # Neo4j returns results like {'f': node} or {'c': node} or {'m': node}
            node = None
            for key in node_data:
                if isinstance(node_data[key], dict):
                    node = node_data[key]
                    break
            
            if not node:
                node = node_data 
            
            # Check if this is a File node (has 'path' and 'extension' fields)
            if node.get('path') and node.get('extension'):
                # This is a File node, use FileReader to get entire file content
                file_path = node.get('path', '')
                if file_path and self.file_reader:
                    result = await self.file_reader.read_file(file_path)
                    if result and not result.error_message and result.content:
                        # Use the extension from the node
                        ext = node.get('extension', '.txt').lower()
                        lang_map = {'.py': 'python', '.js': 'javascript', '.ts': 'typescript', 
                                   '.java': 'java', '.cpp': 'cpp', '.c': 'c'}
                        language = lang_map.get(ext, 'unknown')
                        
                        # Check file size and handle large files
                        lines = result.content.splitlines()
                        total_lines = len(lines)
                        
                        # Special handling for important documentation files
                        is_doc_file = any(name in file_path.lower() for name in ['readme', 'setup.py', 'pyproject.toml'])
                        
                        if total_lines > 500 and not is_doc_file:
                            # For large files, show first 50 lines only
                            logger.warning(f"Large file ({total_lines} lines) at {file_path}, showing preview only")
                            preview_content = "\n".join(lines[:100])
                            preview_content += f"\n\n# ... ({total_lines - 100} more lines omitted)\n"
                            preview_content += f"# Full file: {file_path} ({total_lines} lines total)"
                            
                            return CodeSnippet(
                                qualified_name=f"file:{file_path}",
                                source_code=preview_content,
                                file_path=file_path,
                                start_line=1,
                                end_line=100,  # Only showing first 50 lines
                                language=language,
                                relevance_score=0.8,
                                metadata={"node_type": "File", "name": node.get('name', ''), 
                                         "truncated": True, "total_lines": total_lines},
                                found=True
                            )
                        else:
                            return CodeSnippet(
                                qualified_name=f"file:{file_path}",
                                source_code=result.content,
                                file_path=file_path,
                                start_line=1,
                                end_line=total_lines,
                                language=language,
                                relevance_score=0.8,
                                metadata={"node_type": "File", "name": node.get('name', '')},
                                found=True
                            )
                    else:
                        logger.debug(f"Failed to read file after trying all paths: {file_path}")
                        return None
                else:
                    logger.warning(f"File path empty or FileReader not initialized")
                    return None
            
            # For other nodes (Function, Method, Class), use CodeRetriever
            qualified_name = node.get('qualified_name', '')
            if qualified_name and self.code_retriever:
                logger.debug(f"Retrieving code for: {qualified_name}")
                snippet = await self.code_retriever.find_code_snippet(qualified_name)
                if not snippet.found:
                    logger.debug(f"Code not found for: {qualified_name}, error: {snippet.error_message}")
                return snippet if snippet.found else None
            
            return None
        except Exception as e:
            logger.error(f"Error extracting code from node: {e}")
            return None
    
    async def retrieve(self, query: Union[UserQuery, RefinedQuery], max_results: int = 10) -> RetrievalResult:
        """
        Retrieve code snippets using graph queries.
        
        Args:
            query: The user's query (UserQuery or RefinedQuery)
            max_results: Maximum number of results to return
            
        Returns:
            RetrievalResult containing graph-based code snippets
        """
        # Use base class method to get the appropriate query text for Graph strategy
        query_string = self.extract_query_text(query)
        
        snippets = []
        
        try:
            # Step 1: Connect to Neo4j if not connected
            if not self.neo4j_client:
                await self._connect_neo4j()
            
            # Step 2: Analyze user intent first
            logger.info(f"   Analyzing user intent...")
            intent = await self.query_analyzer.analyze(query_string)
            logger.info(f"   Intent: {intent.analysis}")
            
            # Display text queries in a beautiful box
            if intent.text_queries:
                queries_text = "\n".join([f"{i}. {tq}" for i, tq in enumerate(intent.text_queries, 1)])
                log_query(queries_text, "text")
            
            # Step 3: Generate focused Cypher queries based on intent
            logger.info(f"   Generating Cypher queries from intent...")
            
            # Load the Cypher prompt template and fill in the intent
            cypher_prompt_template = self._load_prompt("start_prompt_cypher.txt")
            
            # Format text queries for the prompt
            text_queries_formatted = '\n'.join(f'- {q}' for q in intent.text_queries)
            
            cypher_prompt = cypher_prompt_template.replace("{user_analysis}", intent.analysis)
            cypher_prompt = cypher_prompt.replace("{text_queries}", text_queries_formatted)
            
            # Get Cypher queries from remote LLM service (import here for lazy loading)
            from agentAnalysis.coderag_instrumented.llm_service import cypher_generator_llm
            from agentAnalysis.coderag_instrumented.models.llm_models import CypherGeneratorRequest
            
            request = CypherGeneratorRequest(
                user_analysis=intent.analysis,
                text_queries=intent.text_queries,
                cypher_prompt_template=cypher_prompt_template,
                system_prompt=self.system_prompt_cypher
            )
            cypher_output = await cypher_generator_llm(request)
            
            logger.info(f"   Generated {len(cypher_output.cypher_queries)} focused Cypher queries")
            
            # Step 4: Execute Cypher queries and process results individually
            snippets = []
            total_nodes = 0
            seen_snippets = set()  # Global deduplication across all queries
            
            for i, cypher_query in enumerate(cypher_output.cypher_queries, 1):
                # Display cypher query beautifully
                log_query(cypher_query, "cypher")
                try:
                    query_results = await self._execute_cypher_query(cypher_query)
                    total_nodes += len(query_results)
                    
                    if query_results:
                        logger.trace(f"      → Found {len(query_results)} nodes")
                        
                        # Process this query's results individually
                        if len(query_results) > 10:
                            logger.warning(f"      Query {i} returned {len(query_results)} nodes, skipping completely")
                            # Skip this query entirely - too many results
                            continue
                        else:
                            # Normal code extraction for this query's reasonable results
                            query_snippets = []
                            for node_data in query_results:
                                try:
                                    snippet = await self._extract_code_from_node(node_data)
                                    if snippet:
                                        query_snippets.append(snippet)
                                        logger.debug(f"      ✓ Extracted: {snippet.file_path} ({snippet.start_line}-{snippet.end_line})")
                                    else:
                                        logger.debug(f"      ✗ Could not extract snippet from node (may not be a code entity)")
                                except Exception as node_err:
                                    logger.error(f"      ✗ Error extracting node: {node_err}")
                            
                            # Add unique snippets from this query
                            for snippet in query_snippets:
                                snippet_key = (snippet.file_path, snippet.start_line, snippet.end_line)
                                if snippet_key not in seen_snippets:
                                    snippets.append(snippet)
                                    seen_snippets.add(snippet_key)
                                    logger.debug(f"      → Added to results: {snippet.file_path}")
                                else:
                                    logger.debug(f"      → Duplicate skipped: {snippet.file_path}")
                                
                except Exception as e:
                    logger.error(f"      Error executing query: {e}")
                    import traceback
                    logger.error(f"      Traceback: {traceback.format_exc()}")
                    continue
            
            logger.debug(f"   Graph retrieved {total_nodes} total nodes across {len(cypher_output.cypher_queries)} queries")
            
            logger.debug(f"   Graph returning {len(snippets)} unique snippets")
            if snippets:
                logger.trace(f"      Top: {snippets[0].qualified_name or snippets[0].file_path.split('/')[-1]}")
            
        except Exception as e:
            logger.error(f"   Error in graph retrieval: {e}")
            # Return error snippet
            snippets.append(CodeSnippet(
                source_code=f"# Error in graph retrieval: {str(e)}",
                file_path="error",
                start_line=1,
                end_line=1,
                language="text",
                relevance_score=0.0,
                found=False,
                error_message=str(e)
            ))
        
        return RetrievalResult(
            strategy=self.strategy,
            snippets=snippets,
            query_used=query_string,
            metadata={
                "user_query": query_string,
                "cypher_queries": cypher_output.cypher_queries if 'cypher_output' in locals() else [],
                "total_nodes": total_nodes if 'total_nodes' in locals() else 0
            }
        )