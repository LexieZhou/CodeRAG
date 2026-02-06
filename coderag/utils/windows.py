"""Window creation and management utilities for code retrieval."""

import os
import glob
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class CodeWindow:
    """Represents a window of code with metadata."""
    
    content: str
    file_path: str
    start_line: int  # 1-indexed
    end_line: int    # exclusive
    window_size: int
    slice_size: int
    language: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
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
            }
        }


class RepoWindowMaker:
    """Creates sliding windows from repository files."""
    
    def __init__(self, repo_path: str, window_size: int = 20, slice_size: int = 2):
        self.repo_path = repo_path
        self.window_size = window_size
        self.slice_size = slice_size
        self.slice_step = max(1, window_size // slice_size)
        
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
        }
        return language_map.get(ext, 'unknown')
        
    def _iterate_repository(self) -> Dict[str, Tuple[str, str]]:
        """Load all supported code files from the repository."""
        # Define file patterns for supported languages
        patterns = [
            '*.py', '*.java', '*.js', '*.jsx', '*.ts', '*.tsx',
            '*.cpp', '*.cc', '*.c', '*.h', '*.hpp', '*.cs',
            '*.go', '*.rs', '*.php', '*.rb', '*.swift', '*.kt',
            '*.scala', '*.r', '*.m', '*.mm'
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
                        loaded_files[rel_path] = (code, language)
                except Exception as e:
                    logger.warning(f"Skipped {fpath}: {e}")
                    continue
                    
        return loaded_files
    
    def _build_windows_for_file(self, file_path: str, code: str, language: str) -> List[CodeWindow]:
        """Build sliding windows for a single file."""
        windows = []
        code_lines = code.splitlines()
        delta_size = self.window_size // 2
        
        # Handle empty file
        if not code_lines:
            return windows
        
        # Special handling for the first window - covers the beginning
        first_window_end = min(len(code_lines), self.window_size)
        first_window_lines = code_lines[0:first_window_end]
        
        # Only add first window if it has content
        if any(line.strip() for line in first_window_lines):
            first_window_text = '\n'.join(first_window_lines)
            first_window = CodeWindow(
                content=first_window_text,
                file_path=file_path,
                start_line=1,  # 1-based indexing
                end_line=first_window_end,  # Exclusive end
                window_size=self.window_size,
                slice_size=self.slice_size,
                language=language
            )
            windows.append(first_window)
        
        # Regular sliding windows - start after the first window to avoid overlap
        # Start from delta_size + slice_step to ensure minimal overlap with first window
        start_position = delta_size + self.slice_step
        
        for line_no in range(start_position, len(code_lines), self.slice_step):
            start_line_no = max(0, line_no - delta_size)
            end_line_no = min(len(code_lines), line_no + delta_size)
            
            window_lines = code_lines[start_line_no:end_line_no]
            # Skip empty windows
            if not any(line.strip() for line in window_lines):
                continue
                
            window_text = '\n'.join(window_lines)
            window = CodeWindow(
                content=window_text,
                file_path=file_path,
                start_line=start_line_no + 1,  # Convert to 1-based
                end_line=end_line_no,  # Keep as exclusive end
                window_size=self.window_size,
                slice_size=self.slice_size,
                language=language
            )
            windows.append(window)
            
        return windows
    
    def build_windows(self) -> List[CodeWindow]:
        """Build all windows for the repository."""
        all_windows = []
        source_files = self._iterate_repository()
        
        for file_path, (code, language) in source_files.items():
            file_windows = self._build_windows_for_file(file_path, code, language)
            all_windows.extend(file_windows)
            
        merged_windows = self._merge_duplicate_windows(all_windows)
        logger.info(f"Built {len(merged_windows)} windows with window_size={self.window_size}, slice_size={self.slice_size}")
        return merged_windows
    
    def _merge_duplicate_windows(self, windows: List[CodeWindow]) -> List[CodeWindow]:
        """Remove duplicate windows based on content and location."""
        unique_windows = {}
        for window in windows:
            key = (window.content, window.file_path, window.start_line, window.end_line)
            if key not in unique_windows:
                unique_windows[key] = window
        return list(unique_windows.values())
    
    def deduplicate_by_content(self, windows: List[CodeWindow]) -> List[CodeWindow]:
        """Merge windows with identical content, preserving all locations in metadata."""
        content_map: Dict[str, CodeWindow] = {}
        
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
                })
            else:
                content_map[hash_key] = window
        
        return list(content_map.values())