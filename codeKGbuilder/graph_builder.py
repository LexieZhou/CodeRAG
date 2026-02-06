#!/usr/bin/env python3
"""

This module provides clean knowledge graph building capabilities with:
- Static analysis using codebase_rag (Tree-sitter parsers)
- Deep analysis using AST for inheritance and import relationships
- Language detection using file extensions (following codebase_rag approach)
- Support for multiple programming languages
"""

import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Optional, List, Set
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codeKGbuilder.codebase_rag.graph_updater import GraphUpdater
from codeKGbuilder.codebase_rag.parser_loader import load_parsers
from codeKGbuilder.codebase_rag.services.graph_service import Neo4jIngestor
from codeKGbuilder.codebase_rag.language_config import LANGUAGE_CONFIGS, IGNORE_DIRS, get_language_config
from codeKGbuilder.graph_database.ast_search import AstManager
from codeKGbuilder.graph_database.ast_search.java_ast_manager import JavaAstManager
from codeKGbuilder.graph_database.ast_search.javascript_ast_manager import JavaScriptAstManager
from codeKGbuilder.graph_database.ast_search.typescript_ast_manager import TypeScriptAstManager


def get_language_from_extension(file_extension: str) -> Optional[str]:
    """Get language name from file extension using centralized config."""
    config = get_language_config(file_extension)
    return config.name if config else None


def scan_repository_files(repo_path: str) -> Dict[str, List[str]]:
    """
    Scan repository and group files by detected language.
    Uses centralized language configuration for detection.
    
    Args:
        repo_path: Path to repository to scan
        
    Returns:
        Dictionary mapping language names to lists of file paths
    """
    files_by_language = defaultdict(list)
    
    print(f"🔍 Scanning repository: {repo_path}")
    
    for root, dirs, files in os.walk(repo_path):
        # Skip ignored directories using centralized IGNORE_DIRS
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        
        for file in files:
            file_path = os.path.join(root, file)
            file_extension = Path(file).suffix.lower()
            
            # Get language from extension using centralized config
            language = get_language_from_extension(file_extension)
            if language:
                files_by_language[language].append(file_path)
    
    # Log detected files
    total_files = sum(len(files) for files in files_by_language.values())
    print(f"📁 Found {total_files} source files across {len(files_by_language)} languages")
    
    for language, file_list in files_by_language.items():
        print(f"   - {language}: {len(file_list)} files")
    
    return dict(files_by_language)


def detect_project_languages(repo_path: str) -> Dict[str, int]:
    """
    Detect languages present in the project and count files.
    Uses centralized language configuration for detection.
    
    Args:
        repo_path: Repository path to analyze
        
    Returns:
        Dictionary mapping language names to file counts
    """
    files_by_language = scan_repository_files(repo_path)
    return {lang: len(files) for lang, files in files_by_language.items()}


def run_static_analysis(repo_path: str, task_id: str, is_clear: bool = True) -> bool:
    """
    Run static analysis using codebase_rag for multi-language parsing.
    
    Args:
        repo_path: Repository path to analyze
        task_id: Task ID for graph isolation  
        is_clear: Whether to clear existing data
        
    Returns:
        True if successful, False if failed
    """
    try:
        print("🚀 Starting unified static analysis...")
        
        repo_to_update = Path(repo_path)
        print(f"📁 Analyzing repository: {repo_to_update}")

        print(f"🔗 Connecting to Neo4j...")

        with create_neo4j_ingestor() as ingestor:
            if is_clear:
                print("🧹 Cleaning database...")
                ingestor.clean_database()
            ingestor.ensure_constraints()

            # Load parsers and queries
            parsers, queries = load_parsers()
            
            if not parsers:
                print("⚠️ No tree-sitter parsers loaded")
                print("   Please install tree-sitter language packages:")
                print("   pip install tree-sitter-python tree-sitter-java tree-sitter-javascript etc.")
                return False

            print(f"✅ Loaded tree-sitter parsers for: {list(parsers.keys())}")
            
            updater = GraphUpdater(ingestor, repo_to_update, parsers, queries)
            updater.run()

        print("✅ Static analysis completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in static analysis: {e}")
        traceback.print_exc()
        return False


def run_python_deep_analysis(repo_path: str, task_id: str) -> bool:
    """
    Run Python deep analysis for inheritance and import relationships.
    
    Args:
        repo_path: Repository path to analyze  
        task_id: Task ID for graph isolation
        
    Returns:
        True if successful, False if failed
    """
    try:
        print("🔍 Starting Python deep analysis...")
        
        # Check if Python files exist first
        files_by_language = scan_repository_files(repo_path)
        if 'python' not in files_by_language or not files_by_language['python']:
            print("⏭️ No Python files found, skipping Python deep analysis")
            return True
        
        print(f"📄 Found {len(files_by_language['python'])} Python files for deep analysis")
        
        with create_neo4j_ingestor() as ingestor:
            ast_manager = AstManager(repo_path, task_id, ingestor)
            ast_manager.run()
        
        print("✅ Python deep analysis completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in Python deep analysis: {e}")
        traceback.print_exc()
        return False


def run_java_deep_analysis(repo_path: str, task_id: str) -> bool:
    """
    Run Java deep analysis for inheritance and import relationships.
    
    Args:
        repo_path: Repository path to analyze
        task_id: Task ID for graph isolation
        
    Returns:
        True if successful, False if failed
    """
    try:
        print("🔍 Starting Java deep analysis...")
        
        # Check if Java files exist first
        files_by_language = scan_repository_files(repo_path)
        if 'java' not in files_by_language or not files_by_language['java']:
            print("⏭️ No Java files found, skipping Java deep analysis")
            return True
            
        print(f"📄 Found {len(files_by_language['java'])} Java files for deep analysis")
        
        with create_neo4j_ingestor() as ingestor:
            java_ast_manager = JavaAstManager(repo_path, task_id, ingestor)
            java_ast_manager.run(files_by_language['java'])
        
        print("✅ Java deep analysis completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in Java deep analysis: {e}")
        traceback.print_exc()
        return False


def run_javascript_deep_analysis(repo_path: str, task_id: str) -> bool:
    """
    Run JavaScript deep analysis for inheritance and import relationships.
    
    Args:
        repo_path: Repository path to analyze
        task_id: Task ID for graph isolation
        
    Returns:
        True if successful, False if failed
    """
    try:
        print("🔍 Starting JavaScript deep analysis...")
        
        # Check if JavaScript files exist first
        files_by_language = scan_repository_files(repo_path)
        if 'javascript' not in files_by_language or not files_by_language['javascript']:
            print("⏭️ No JavaScript files found, skipping JavaScript deep analysis")
            return True
            
        print(f"📄 Found {len(files_by_language['javascript'])} JavaScript files for deep analysis")
        
        with create_neo4j_ingestor() as ingestor:
            javascript_ast_manager = JavaScriptAstManager(repo_path, task_id, ingestor)
            javascript_ast_manager.run(files_by_language['javascript'])
        
        print("✅ JavaScript deep analysis completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in JavaScript deep analysis: {e}")
        traceback.print_exc()
        return False


def run_typescript_deep_analysis(repo_path: str, task_id: str) -> bool:
    """
    Run TypeScript deep analysis for inheritance and import relationships.
    
    Args:
        repo_path: Repository path to analyze
        task_id: Task ID for graph isolation
        
    Returns:
        True if successful, False if failed
    """
    try:
        print("🔍 Starting TypeScript deep analysis...")
        files_by_language = scan_repository_files(repo_path)
        if 'typescript' not in files_by_language or not files_by_language['typescript']:
            print("⏭️ No TypeScript files found, skipping TypeScript deep analysis")
            return True
            
        print(f"📄 Found {len(files_by_language['typescript'])} TypeScript files for deep analysis")
        
        with create_neo4j_ingestor() as ingestor:
            typescript_ast_manager = TypeScriptAstManager(repo_path, task_id, ingestor)
            typescript_ast_manager.run(files_by_language['typescript'])
        
        print("✅ TypeScript deep analysis completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in TypeScript deep analysis: {e}")
        traceback.print_exc()
        return False


def create_neo4j_ingestor():
    """Factory function to create Neo4jIngestor with settings from Settings class."""
    from coderag.config.settings import Settings
    return Neo4jIngestor(
        uri=Settings.NEO4J_URI,
        username=Settings.NEO4J_USERNAME,
        password=Settings.NEO4J_PASSWORD
    )


class KnowledgeGraphBuilder:
    """Standalone Knowledge Graph Builder for code repositories."""
    
    def __init__(self):
        """Initialize the knowledge graph builder."""
        pass
    
    def build_graph(self, 
                   repo_path: str,
                   task_id: str,
                   is_clear: bool = True,
                   progress_callback: Optional[callable] = None) -> Optional[str]:
        """
        Build knowledge graph for a code repository.
        
        Args:
            repo_path: Path to the repository to analyze
            task_id: Unique task identifier for graph isolation
            is_clear: Whether to clear existing graph data
            progress_callback: Optional callback for progress updates
            
        Returns:
            None if successful, error message if failed
        """
        print(f"🎯 Starting knowledge graph construction for: {repo_path}")
        
        # Validate repository path
        if not os.path.exists(repo_path):
            return f"Error: Repository path '{repo_path}' does not exist"
        
        start_time = time.time()

        if progress_callback:
            progress_callback(0.1)  # 10% - starting

        # Detect languages in the project using codebase_rag approach
        detected_languages = detect_project_languages(repo_path)
        if detected_languages:
            lang_info = ', '.join([f'{lang} ({count} files)' for lang, count in detected_languages.items()])
            print(f"🔍 Detected languages: {lang_info}")
        else:
            print("⚠️ No supported languages detected in project")
            return "Error: No supported source files found"

        # Run unified static analysis
        print("🚀 Running unified multi-language static analysis...")
        static_success = run_static_analysis(repo_path, task_id, is_clear)
        
        if static_success:
            print("✅ Static analysis completed successfully!")
            if progress_callback:
                progress_callback(0.7)  # 70% - static analysis completed
        else:
            print("❌ Static analysis failed")
            if progress_callback:
                progress_callback(1.0)  # Complete with error
            return "Error: Static analysis failed"

        # Run deep analysis for detected languages
        print("🔬 Running deep analysis for inheritance and imports...")
        
        deep_analysis_results = {}
        
        # Python deep analysis (only if Python files exist)
        if 'python' in detected_languages:
            print("🐍 Running Python deep analysis...")
            deep_analysis_results['python'] = run_python_deep_analysis(repo_path, task_id)
            
            if deep_analysis_results['python']:
                print("✅ Python deep analysis completed successfully!")
            else:
                print("⚠️ Python deep analysis encountered issues but continuing...")
        else:
            print("⏭️ Skipping Python deep analysis (no Python files found)")
        
        # Java deep analysis (only if Java files exist)
        if 'java' in detected_languages:
            print("☕ Running Java deep analysis...")
            deep_analysis_results['java'] = run_java_deep_analysis(repo_path, task_id)
            
            if deep_analysis_results['java']:
                print("✅ Java deep analysis completed successfully!")
            else:
                print("⚠️ Java deep analysis encountered issues but continuing...")
        else:
            print("⏭️ Skipping Java deep analysis (no Java files found)")
        
        # JavaScript deep analysis (only if JavaScript files exist)
        if 'javascript' in detected_languages:
            print("🟨 Running JavaScript deep analysis...")
            deep_analysis_results['javascript'] = run_javascript_deep_analysis(repo_path, task_id)
            
            if deep_analysis_results['javascript']:
                print("✅ JavaScript deep analysis completed successfully!")
            else:
                print("⚠️ JavaScript deep analysis encountered issues but continuing...")
        else:
            print("⏭️ Skipping JavaScript deep analysis (no JavaScript files found)")
        
        # TypeScript deep analysis (only if TypeScript files exist)
        if 'typescript' in detected_languages:
            print("🔷 Running TypeScript deep analysis...")
            deep_analysis_results['typescript'] = run_typescript_deep_analysis(repo_path, task_id)
            
            if deep_analysis_results['typescript']:
                print("✅ TypeScript deep analysis completed successfully!")
            else:
                print("⚠️ TypeScript deep analysis encountered issues but continuing...")
        else:
            print("⏭️ Skipping TypeScript deep analysis (no TypeScript files found)")

        # Final progress update
        if progress_callback:
            progress_callback(1.0)  # 100% - complete

        # Summary
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"🎉 Knowledge graph construction completed!")
        print(f"⏱️ Total time: {int(elapsed_time)} seconds")
        print(f"📊 Languages processed: {list(detected_languages.keys())}")
        
        # Check if any deep analysis failed
        failed_analyses = [lang for lang, success in deep_analysis_results.items() if not success]
        if failed_analyses:
            print(f"⚠️ Some deep analyses had issues: {failed_analyses}")
        
        return None  # Success

def main():
    """Main entry point for the knowledge graph builder."""
    
    if len(sys.argv) != 3:
        print("Usage: python graph_builder.py <repo_path> <task_id>")
        print("  Build knowledge graph for the specified repository")
        sys.exit(1)
    
    repo_path = sys.argv[1]
    task_id = sys.argv[2]
    
    if not os.path.exists(repo_path):
        print(f"Error: Repository path '{repo_path}' does not exist")
        sys.exit(1)
    
    builder = KnowledgeGraphBuilder()
    result = builder.build_graph(repo_path, task_id, is_clear=True)
    
    if result is None:
        print("✅ Success! Knowledge graph built successfully")
        sys.exit(0)
    else:
        print(f"❌ Failed: {result}")
        sys.exit(1)


if __name__ == "__main__":
    main()