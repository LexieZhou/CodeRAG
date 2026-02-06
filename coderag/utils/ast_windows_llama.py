"""AST-based window creation utilities using LlamaIndex CodeSplitter."""

import os
import glob
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from loguru import logger

try:
    from llama_index.core.node_parser import CodeSplitter
except ImportError:
    logger.error("llama-index-core not installed. Please run: uv add llama-index-core")
    raise


@dataclass
class ASTCodeWindow:
    """Represents an AST-based window of code with metadata.
    
    This class maintains full compatibility with the original ASTCodeWindow
    from ast_windows.py while using LlamaIndex CodeSplitter underneath.
    """
    
    content: str
    file_path: str
    start_line: int  # 1-indexed
    end_line: int    # exclusive
    window_size: int  # Now represents chunk_lines directly
    slice_size: int   # Now represents chunk_lines_overlap directly
    language: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)
    ast_ancestors: List[str] = field(default_factory=list)  # Class/function path
    
    @property
    def location_key(self) -> Tuple[str, int, int]:
        """Returns a unique key based on location."""
        return (self.file_path, self.start_line, self.end_line)
    
    @property
    def content_hash(self) -> str:
        """Returns a hash of the text content."""
        import hashlib
        return hashlib.md5(self.content.encode()).hexdigest()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage/embedding."""
        return {
            "text": self.content,
            "metadata": {
                **self.metadata,
                "file_path": self.file_path,
                "start_line": self.start_line,
                "end_line": self.end_line,
                "language": self.language,
                "window_size": self.window_size,
                "slice_size": self.slice_size,
                "ast_ancestors": self.ast_ancestors,
            }
        }


class RepoASTChunker:
    """Creates AST-based chunks from repository files using LlamaIndex CodeSplitter.
    
    This implementation replaces astchunk with LlamaIndex's CodeSplitter while
    maintaining the same interface for backward compatibility.
    
    IMPORTANT: window_size and slice_size now directly represent line counts,
    not character counts.
    """
    
    def __init__(self, repo_path: str, window_size: int = 30, slice_size: int = 5):
        """
        Initialize AST chunker using LlamaIndex.
        
        Args:
            repo_path: Path to repository
            window_size: Number of lines per chunk (default 30)
            slice_size: Number of overlapping lines between chunks (default 10)
        """
        self.repo_path = repo_path
        self.window_size = window_size
        self.slice_size = slice_size 
        
        # LlamaIndex parameters
        self.chunk_lines = window_size
        self.chunk_lines_overlap = slice_size
        
        logger.info(
            f"Initialized RepoASTChunker with LlamaIndex: "
            f"chunk_lines={self.chunk_lines}, "
            f"chunk_lines_overlap={self.chunk_lines_overlap}"
        )
        
    def _get_language(self, file_path: str) -> str:
        """Detect language from file extension."""
        ext = os.path.splitext(file_path)[1].lower()
        language_map = {
            '.py': 'python',
            '.java': 'java',
            '.js': 'javascript',
            '.jsx': 'javascript',
            '.ts': 'typescript',
            '.tsx': 'typescript',
            '.cpp': 'cpp',
            '.cc': 'cpp',
            '.c': 'c',
            '.h': 'c',
            '.hpp': 'cpp',
            '.cs': 'csharp',
            '.go': 'go',
            '.rs': 'rust',
            '.php': 'php',
            '.rb': 'ruby',
            '.swift': 'swift',
            '.kt': 'kotlin',
            '.scala': 'scala',
            '.r': 'r',
            '.m': 'objective-c',
            '.mm': 'objective-cpp',
            '.lua': 'lua',
            '.jl': 'julia',
            '.sh': 'bash',
            '.html': 'html',
            '.css': 'css',
            '.xml': 'xml',
            '.json': 'json',
            '.yaml': 'yaml',
            '.yml': 'yaml',
            '.toml': 'toml',
            '.md': 'markdown',
            '.rst': 'rst',
            '.tex': 'latex',
        }
        return language_map.get(ext, 'unknown')
    
    def _map_language_for_llamaindex(self, language: str) -> Optional[str]:
        """Map our language names to LlamaIndex/tree-sitter supported languages.
        
        LlamaIndex CodeSplitter uses tree-sitter and supports many languages.
        This mapping ensures compatibility.
        """
        # LlamaIndex uses tree-sitter language names
        llamaindex_map = {
            'python': 'python',
            'java': 'java',
            'javascript': 'javascript',
            'typescript': 'typescript',
            'cpp': 'cpp',
            'c': 'c',
            'csharp': 'c_sharp',  # Note: tree-sitter uses c_sharp
            'go': 'go',
            'rust': 'rust',
            'php': 'php',
            'ruby': 'ruby',
            'swift': 'swift',
            'kotlin': 'kotlin',
            'scala': 'scala',
            'r': 'r',
            'objective-c': 'objc',
            'objective-cpp': 'objcpp',
            'lua': 'lua',
            'julia': 'julia',
            'bash': 'bash',
            'html': 'html',
            'css': 'css',
            'json': 'json',
            'yaml': 'yaml',
            'toml': 'toml',
            'markdown': 'markdown',
            'rst': 'rst',
            'latex': 'latex',
        }
        return llamaindex_map.get(language)
        
    def _iterate_repository(self) -> Dict[str, Tuple[str, str]]:
        """Load all supported code files from the repository."""
        # Include a broader set of patterns since LlamaIndex supports more languages
        patterns = [
            '*.py',   # Python
            '*.java', # Java
            '*.js', '*.jsx',  # JavaScript
            '*.ts', '*.tsx',  # TypeScript
            '*.cpp', '*.cc', '*.c', '*.h', '*.hpp',  # C/C++
            '*.cs',   # C#
            '*.go',   # Go
            '*.rs',   # Rust
            '*.php',  # PHP
            '*.rb',   # Ruby
            '*.swift',# Swift
            '*.kt',   # Kotlin
            '*.scala',# Scala
            '*.r',    # R
            '*.m', '*.mm',  # Objective-C/C++
            '*.lua',  # Lua
            '*.jl',   # Julia
            '*.sh',   # Shell/Bash
        ]
        
        loaded_files = {}
        for pattern in patterns:
            file_pattern = os.path.join(self.repo_path, "**", pattern)
            files = glob.glob(file_pattern, recursive=True)
            
            for fpath in files:
                # Skip cache directories
                if '.coderag_cache' in fpath or '__pycache__' in fpath:
                    continue
                    
                try:
                    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                        code = f.read()
                        rel_path = os.path.relpath(fpath, self.repo_path)
                        language = self._get_language(fpath)
                        
                        # Include if language is supported or unknown (will use fallback)
                        loaded_files[rel_path] = (code, language)
                except Exception as e:
                    logger.warning(f"Skipped {fpath}: {e}")
                    continue
                    
        return loaded_files
    
    def _extract_line_info_from_chunk(self, start_char: int, end_char: int, full_code: str) -> Tuple[int, int]:
        """Extract line numbers for a chunk using character indices from LlamaIndex.
        
        Returns (start_line, end_line) both 1-indexed.
        """
        start_line = full_code.count('\n', 0, start_char) + 1
        end_line = full_code.count('\n', 0, end_char) + 1
        
        return (start_line, end_line)
    
    def _extract_ast_ancestors(self, chunk_text: str, language: str) -> List[str]:
        """Extract class and function names from the chunk for ast_ancestors.
        
        This is a simplified extraction that looks for common patterns.
        For full AST analysis, we'd need tree-sitter parsing.
        """
        ancestors = []
        
        if language == 'python':
            lines = chunk_text.splitlines()
            for line in lines:
                stripped = line.strip()
                if stripped.startswith('class '):
                    # Extract class name
                    parts = stripped[6:].split('(')[0].split(':')[0].strip()
                    if parts:
                        ancestors.append(f"class:{parts}")
                elif stripped.startswith('def '):
                    # Extract function name
                    parts = stripped[4:].split('(')[0].strip()
                    if parts:
                        ancestors.append(f"function:{parts}")
                        
        elif language in ['java', 'csharp', 'cpp', 'c']:
            lines = chunk_text.splitlines()
            for line in lines:
                stripped = line.strip()
                if 'class ' in stripped:
                    # Simple class extraction
                    parts = stripped.split('class ')
                    if len(parts) > 1:
                        class_name = parts[1].split()[0].strip('{:')
                        if class_name:
                            ancestors.append(f"class:{class_name}")
                            
        # Return unique ancestors
        return list(dict.fromkeys(ancestors))
    
    def _build_chunks_for_file(self, file_path: str, code: str, language: str) -> List[ASTCodeWindow]:
        """Build AST-based chunks for a single file using LlamaIndex CodeSplitter."""
        chunks = []
        
        # Map language to LlamaIndex format
        llama_language = self._map_language_for_llamaindex(language)
        
        if not llama_language:
            logger.debug(f"Language {language} not directly supported by LlamaIndex, using fallback")
            return self._fallback_chunking(file_path, code, language)
        
        try:
            # Create CodeSplitter for this specific language
            splitter = CodeSplitter(
                language=llama_language,
                chunk_lines=self.chunk_lines,
                chunk_lines_overlap=self.chunk_lines_overlap
            )
            
            # Create a Document from the code
            from llama_index.core import Document
            doc = Document(text=code, metadata={'file_path': file_path})
            
            # Get nodes with character indices
            nodes = splitter.get_nodes_from_documents([doc])
            
            # Convert nodes to ASTCodeWindow objects
            for idx, node in enumerate(nodes):
                chunk_text = node.text
                if not chunk_text.strip():
                    continue
                
                # Extract line information using character indices
                start_char = getattr(node, 'start_char_idx', 0)
                end_char = getattr(node, 'end_char_idx', len(code))
                start_line, end_line = self._extract_line_info_from_chunk(
                    start_char, end_char, code
                )
                
                # Extract simplified AST ancestors
                ast_ancestors = self._extract_ast_ancestors(chunk_text, language)
                
                # Create window compatible with existing system
                window = ASTCodeWindow(
                    content=chunk_text,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    window_size=self.window_size,  # Store original window_size
                    slice_size=self.slice_size,    # Store original slice_size
                    language=language,
                    metadata={
                        "chunker": "llamaindex",
                        "chunk_index": idx,
                        "total_chunks": len(nodes),
                        "llama_language": llama_language,
                    },
                    ast_ancestors=ast_ancestors
                )
                chunks.append(window)
                
        except Exception as e:
            logger.warning(f"Failed to create LlamaIndex chunks for {file_path}: {e}")
            # Fallback to simple line-based chunking
            chunks = self._fallback_chunking(file_path, code, language)
            
        return chunks
    
    def _fallback_chunking(self, file_path: str, code: str, language: str) -> List[ASTCodeWindow]:
        """Fallback to simple line-based chunking when AST parsing fails."""
        chunks = []
        lines = code.splitlines()
        
        if not lines:
            return chunks
        
        # Use the line-based parameters directly
        chunk_size = self.window_size
        overlap = self.slice_size
        
        for i in range(0, len(lines), chunk_size - overlap):
            start_idx = i
            end_idx = min(i + chunk_size, len(lines))
            
            chunk_lines_content = lines[start_idx:end_idx]
            if not any(line.strip() for line in chunk_lines_content):
                continue
            
            chunk_content = '\n'.join(chunk_lines_content)
            window = ASTCodeWindow(
                content=chunk_content,
                file_path=file_path,
                start_line=start_idx + 1,  # 1-indexed
                end_line=end_idx + 1,  # exclusive
                window_size=self.window_size,
                slice_size=self.slice_size,
                language=language,
                metadata={
                    "chunker": "fallback",
                    "fallback": True
                },
                ast_ancestors=[]
            )
            chunks.append(window)
            
        return chunks
    
    def build_windows(self) -> List[ASTCodeWindow]:
        """Build all AST-based windows for the repository."""
        all_windows = []
        source_files = self._iterate_repository()
        
        for file_path, (code, language) in source_files.items():
            file_chunks = self._build_chunks_for_file(file_path, code, language)
            all_windows.extend(file_chunks)
            
        merged_windows = self._merge_duplicate_windows(all_windows)
        logger.info(
            f"Built {len(merged_windows)} chunks using LlamaIndex CodeSplitter "
            f"(window_size={self.window_size} lines, slice_size={self.slice_size} lines)"
        )
        return merged_windows
    
    def _merge_duplicate_windows(self, windows: List[ASTCodeWindow]) -> List[ASTCodeWindow]:
        """Remove duplicate windows based on content and location."""
        unique_windows = {}
        for window in windows:
            key = (window.content, window.file_path, window.start_line, window.end_line)
            if key not in unique_windows:
                unique_windows[key] = window
        return list(unique_windows.values())
    
    def deduplicate_by_content(self, windows: List[ASTCodeWindow]) -> List[ASTCodeWindow]:
        """Merge windows with identical content, preserving all locations in metadata."""
        content_map: Dict[str, ASTCodeWindow] = {}
        
        for window in windows:
            hash_key = window.content_hash
            
            if hash_key in content_map:
                # Add duplicate location to metadata
                existing = content_map[hash_key]
                if "duplicate_locations" not in existing.metadata:
                    existing.metadata["duplicate_locations"] = []
                existing.metadata["duplicate_locations"].append({
                    "file_path": window.file_path,
                    "start_line": window.start_line,
                    "end_line": window.end_line,
                    "ast_ancestors": window.ast_ancestors,
                })
            else:
                content_map[hash_key] = window
        
        return list(content_map.values())


# Compatibility aliases for easy switching
RepoWindowMaker = RepoASTChunker
CodeWindow = ASTCodeWindow