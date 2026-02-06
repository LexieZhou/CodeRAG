"""
Language detection utilities for CodeRAG.

Provides functions to detect programming languages and file extensions in a repository.
"""

from pathlib import Path
from typing import List, Dict
from collections import Counter
from loguru import logger


# Common programming language extensions
PROGRAMMING_EXTENSIONS = {
    '.py', '.pyx', '.pyi',  # Python
    '.js', '.jsx', '.mjs',  # JavaScript
    '.ts', '.tsx',  # TypeScript
    '.java',  # Java
    '.cpp', '.cc', '.cxx', '.c', '.h', '.hpp',  # C/C++
    '.cs',  # C#
    '.go',  # Go
    '.rs',  # Rust
    '.rb',  # Ruby
    '.php',  # PHP
    '.swift',  # Swift
    '.kt', '.kts',  # Kotlin
    '.scala',  # Scala
    '.r', '.R',  # R
    '.m', '.mm',  # Objective-C
    '.lua',  # Lua
    '.jl',  # Julia
    '.dart',  # Dart
    '.hs',  # Haskell
    '.clj', '.cljs',  # Clojure
    '.elm',  # Elm
    '.ex', '.exs',  # Elixir
}

# Extension to language name mapping
EXTENSION_TO_LANGUAGE = {
    '.py': 'python',
    '.pyx': 'python',
    '.pyi': 'python',
    '.js': 'javascript',
    '.jsx': 'javascript',
    '.mjs': 'javascript',
    '.ts': 'typescript',
    '.tsx': 'typescript',
    '.java': 'java',
    '.go': 'go',
    '.rs': 'rust',
    '.cpp': 'cpp',
    '.cc': 'cpp',
    '.cxx': 'cpp',
    '.c': 'c',
    '.h': 'c',
    '.hpp': 'cpp',
    '.cs': 'csharp',
    '.rb': 'ruby',
    '.php': 'php',
    '.swift': 'swift',
    '.kt': 'kotlin',
    '.kts': 'kotlin',
    '.scala': 'scala',
    '.r': 'r',
    '.R': 'r',
    '.m': 'objective-c',
    '.mm': 'objective-c',
    '.lua': 'lua',
    '.jl': 'julia',
    '.dart': 'dart',
    '.hs': 'haskell',
    '.clj': 'clojure',
    '.cljs': 'clojure',
    '.elm': 'elm',
    '.ex': 'elixir',
    '.exs': 'elixir',
}

# Directories and patterns to exclude
EXCLUDE_PATTERNS = {
    '__pycache__',
    'node_modules', 
    'venv',
    '.venv',
    'dist',
    'build',
    '.git',
    'target',  # Java/Rust
    'bin',
    'obj',  # .NET
}


def should_exclude_path(file_path: Path) -> bool:
    """Check if a file path should be excluded from analysis."""
    path_str = str(file_path)
    
    # Skip hidden directories
    if any(part.startswith('.') for part in file_path.parts):
        return True
    
    # Skip common non-source locations
    for pattern in EXCLUDE_PATTERNS:
        if pattern in path_str:
            return True
    
    return False


def count_file_extensions(repo_path: str) -> Dict[str, int]:
    """
    Count programming language files by extension in a repository.
    
    Args:
        repo_path: Path to the repository
        
    Returns:
        Dictionary mapping extensions to file counts
    """
    path = Path(repo_path)
    if not path.exists():
        return {}
    
    ext_counter = Counter()
    
    for file_path in path.rglob('*'):
        if file_path.is_file():
            ext = file_path.suffix.lower()
            
            # Only count programming language extensions
            if ext in PROGRAMMING_EXTENSIONS:
                # Skip excluded paths
                if not should_exclude_path(file_path):
                    ext_counter[ext] += 1
    
    return dict(ext_counter)


def detect_file_extensions(repo_path: str, threshold: float = 0.1) -> List[str]:
    """
    Detect the primary file extensions used in a repository.
    
    Args:
        repo_path: Path to the repository
        threshold: Minimum proportion (0-1) of the most common extension 
                  for an extension to be included
        
    Returns:
        List of file extensions (e.g., ['.py', '.ts'])
    """
    if not repo_path or not Path(repo_path).exists():
        logger.debug(f"Path does not exist: {repo_path}, defaulting to ['.py']")
        return ['.py']
    
    ext_counts = count_file_extensions(repo_path)
    
    if not ext_counts:
        logger.debug("No programming files found, defaulting to ['.py']")
        return ['.py']
    
    # Get extensions that meet the threshold
    max_count = max(ext_counts.values())
    min_count = max_count * threshold
    
    selected_extensions = [
        ext for ext, count in ext_counts.items() 
        if count >= min_count
    ]
    
    if selected_extensions:
        logger.info(f"Detected file extensions in repository: {selected_extensions}")
        return selected_extensions
    
    return ['.py']


def detect_primary_language(repo_path: str) -> str:
    """
    Detect the primary programming language of a repository.
    
    Args:
        repo_path: Path to the repository
        
    Returns:
        Language name (e.g., 'python', 'typescript', 'javascript')
    """
    if not repo_path or not Path(repo_path).exists():
        logger.debug(f"Path does not exist: {repo_path}, defaulting to 'python'")
        return 'python'
    
    ext_counts = count_file_extensions(repo_path)
    
    if not ext_counts:
        logger.debug("No programming files found, defaulting to 'python'")
        return 'python'
    
    # Map extensions to languages and sum counts
    lang_counter = Counter()
    for ext, count in ext_counts.items():
        if ext in EXTENSION_TO_LANGUAGE:
            lang = EXTENSION_TO_LANGUAGE[ext]
            lang_counter[lang] += count
    
    if lang_counter:
        primary_lang = lang_counter.most_common(1)[0][0]
        logger.info(f"Detected primary language: {primary_lang}")
        return primary_lang
    
    return 'python'