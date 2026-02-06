from pathlib import Path

from loguru import logger
from pydantic_ai import RunContext, Tool

from codeKGbuilder.codebase_rag.services.graph_service import Neo4jIngestor
from coderag.models.retrieval import CodeSnippet


class CodeRetriever:
    """Service to retrieve code snippets using the graph and filesystem."""

    def __init__(self, project_root: str, ingestor: Neo4jIngestor):
        self.project_root = Path(project_root).resolve()
        self.ingestor = ingestor
        logger.info(f"CodeRetriever initialized with root: {self.project_root}")

    async def find_code_snippet(self, qualified_name: str) -> CodeSnippet:
        """Finds a code snippet by querying the graph for its location."""
        logger.info(f"[CodeRetriever] Searching for: {qualified_name}")

        query = """
            MATCH (n) WHERE n.qualified_name = $qn
            RETURN n.name AS name, n.start_line AS start, n.end_line AS end, n.path AS path, n.docstring AS docstring
            LIMIT 1
        """
        params = {"qn": qualified_name}
        try:
            # Use the ingestor's public interface
            results = self.ingestor.fetch_all(query, params)

            if not results:
                return CodeSnippet(
                    qualified_name=qualified_name,
                    source_code="",
                    file_path="",
                    start_line=0,
                    end_line=0,
                    language="unknown",
                    relevance_score=0.0,
                    found=False,
                    error_message="Entity not found in graph."
                )

            res = results[0]
            file_path_str = res.get("path")
            start_line = res.get("start")
            end_line = res.get("end")

            if not all([file_path_str, start_line, end_line]):
                return CodeSnippet(
                    qualified_name=qualified_name,
                    source_code="",
                    file_path=file_path_str or "",
                    start_line=0,
                    end_line=0,
                    language="unknown",
                    relevance_score=0.0,
                    found=False,
                    error_message="Graph entry is missing location data."
                )

            full_path = self.project_root / file_path_str
            with full_path.open("r", encoding="utf-8") as f:
                all_lines = f.readlines()

            # Check snippet size and handle large snippets
            total_lines = end_line - start_line + 1
            if total_lines > 500:
                # For large snippets, just show first 50 lines with metadata
                logger.warning(f"Large snippet ({total_lines} lines) for {qualified_name}, showing preview only")
                preview_lines = all_lines[start_line - 1 : min(start_line + 49, end_line)]
                source_code = "".join(preview_lines)
                source_code += f"\n\n# ... ({total_lines - 50} more lines omitted)\n"
                source_code += f"# Full range: lines {start_line}-{end_line} in {file_path_str}"
            else:
                # For normal snippets, return full code
                snippet_lines = all_lines[start_line - 1 : end_line]
                source_code = "".join(snippet_lines)

            # Determine language from file extension
            language = "python"
            if file_path_str:
                from pathlib import Path
                ext = Path(file_path_str).suffix.lower()
                lang_map = {'.py': 'python', '.js': 'javascript', '.ts': 'typescript', 
                           '.java': 'java', '.cpp': 'cpp', '.c': 'c'}
                language = lang_map.get(ext, 'unknown')
                
            return CodeSnippet(
                qualified_name=qualified_name,
                source_code=source_code,
                file_path=file_path_str,
                start_line=start_line,
                end_line=end_line,
                language=language,
                relevance_score=1.0,
                docstring=res.get("docstring"),
                found=True
            )
        except Exception as e:
            logger.error(f"[CodeRetriever] Error: {e}", exc_info=True)
            return CodeSnippet(
                qualified_name=qualified_name,
                source_code="",
                file_path="",
                start_line=0,
                end_line=0,
                language="unknown",
                relevance_score=0.0,
                found=False,
                error_message=str(e)
            )


def create_code_retrieval_tool(code_retriever: CodeRetriever) -> Tool:
    """Factory function to create the code snippet retrieval tool."""

    async def get_code_snippet(ctx: RunContext, qualified_name: str) -> CodeSnippet:
        """Retrieves the source code for a given qualified name."""
        logger.info(f"[Tool:GetCode] Retrieving code for: {qualified_name}")
        return await code_retriever.find_code_snippet(qualified_name)

    return Tool(
        function=get_code_snippet,
        description="Retrieves the source code for a specific function, class, or method using its full qualified name.",
    )
