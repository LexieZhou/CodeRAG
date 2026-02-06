"""
Query window builder for code completion reranking.
Constructs realistic code windows by inserting predictions into context.
"""

import re
from pathlib import Path
from typing import List, Optional, Tuple
from loguru import logger


class QueryWindowBuilder:
    """Builds query windows by inserting predicted code into original context."""
    
    def __init__(self, repo_path: str = None, window_size: int = 50, delta_size: int = 10):
        """
        Initialize the query window builder.
        
        Args:
            repo_path: Path to the repository root
            window_size: Total size of the window in lines
            delta_size: Lines before the insertion point to include
        """
        self.repo_path = Path(repo_path) if repo_path else Path.cwd()
        self.window_size = window_size
        self.delta_size = delta_size
    
    def build_query_window(
        self, 
        predicted_code: str,
        file_path: str = None,
        line_no: int = None,
        context_start_lineno: int = 0
    ) -> str:
        """
        Build a query window by inserting predicted code into source file context.
        
        Args:
            predicted_code: The predicted completion
            file_path: Path to the source file (relative to repo root)
            line_no: Line number where to insert (0-based, matching the reference)
            context_start_lineno: Minimum line number for window start (from original context)
            
        Returns:
            Integrated code window for reranking
        """
        if file_path:
            try:
                # Construct full path
                full_path = self.repo_path / file_path
                
                if not full_path.exists():
                    logger.warning(f"File not found: {full_path}, falling back to query")
                    return ""
                
                # Read the source file
                with open(full_path, 'r', encoding='utf-8') as f:
                    original_code = f.read()
                code_lines = original_code.splitlines()
                
                prediction_lines = [line for line in predicted_code.splitlines() if line.strip()]
                
                # Insert prediction at the specified line (following reference logic)
                new_code_lines = code_lines[:line_no] + prediction_lines
                

                delta_size = self.window_size // 2
                start_line_no = max(context_start_lineno, line_no - delta_size)
                end_line_no = min(len(new_code_lines), line_no + self.window_size - delta_size)
                window_lines = [line for line in new_code_lines[start_line_no:end_line_no] if line.strip()]
                
                if not window_lines:  # All empty lines
                    logger.warning(f"Empty window for file {file_path} at line {line_no}")
                    return ""
                
                query_window = '\n'.join(window_lines)
                
                logger.debug(f"Built query window from {file_path}: {len(window_lines)} lines, insertion at line {line_no}")
                
                return query_window
                
            except Exception as e:
                logger.error(f"Error reading file {file_path}: {e}")
                return ""
        
        else:
            logger.error("Neither file_path nor original_query provided")
            return ""


def build_reranking_query_window(
    predicted_code: str,
    original_query: str = None,
    file_path: str = None,
    repo_path: str = None,
    line_no: Optional[int] = None,
    context_start_lineno: int = 0,
    window_size: int = 50
) -> str:
    """
    Convenience function to build a query window for reranking.
    
    Args:
        predicted_code: The predicted completion
        original_query: The original incomplete code context (fallback if no file_path)
        file_path: Path to the source file (relative to repo root)
        repo_path: Path to the repository root
        line_no: Line number where to insert (0-based)
        context_start_lineno: Minimum line number for window start
        window_size: Size of the context window
        
    Returns:
        Integrated code window suitable for reranking
    """
    builder = QueryWindowBuilder(repo_path=repo_path, window_size=window_size)
    return builder.build_query_window(
        predicted_code=predicted_code,
        file_path=file_path,
        line_no=line_no,
        context_start_lineno=context_start_lineno
    )