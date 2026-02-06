import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import toml
from loguru import logger
from tree_sitter import Node, Parser, QueryCursor

from .services.graph_service import Neo4jIngestor
from .language_config import LanguageConfig, get_language_config


class GraphUpdater:
    """Parses code using Tree-sitter and updates the graph."""

    def __init__(
        self,
        ingestor: Neo4jIngestor,
        repo_path: Path,
        parsers: dict[str, Parser],
        queries: dict[str, Any],
    ):
        self.ingestor = ingestor
        self.repo_path = repo_path
        self.parsers = parsers
        self.queries = queries
        self.project_name = repo_path.name
        self.structural_elements: dict[Path, str | None] = {}
        self.function_registry: dict[str, str] = {}  # {qualified_name: type}
        self.simple_name_lookup: dict[str, set[str]] = defaultdict(set)
        self.ast_cache: dict[Path, tuple[Node, str]] = {}
        self.file_relationships: list = []  # Store CONTAINS_FILE relationships for later
        self.definition_relationships: list = []  # Store DEFINES/CONTAINS_MODULE relationships for later
        self.ignore_dirs = {
            ".git",
            "venv",
            ".venv",
            "__pycache__",
            "node_modules",
            "build",
            "dist",
            ".eggs",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".claude",
        }

    def run(self) -> None:
        """Orchestrates the parsing and ingestion process."""
        self.ingestor.create_node_immediate("Project", {"name": self.project_name})
        logger.info(f"Ensuring Project: {self.project_name}")

        logger.info("--- Pass 1: Creating Package and Folder Nodes (immediate) ---") # Folder, File, Package
        self._identify_structure_nodes_only()
        
        logger.info("--- Pass 2: Creating Structural Relationships (immediate) ---") # CONTAINS_PACKAGE, CONTAINS_FOLDER
        self._create_structural_relationships()

        logger.info("\n--- Pass 3: Processing Files and Creating All Nodes (immediate) ---") # Module, Function, Class, Method, Interface
        self._process_files_nodes_only()

        logger.info("--- Pass 4: Creating Remaining Definition Relationships (immediate) ---")
        self._create_definition_relationships()

        logger.info(
            f"\n--- Found {len(self.function_registry)} functions/methods in codebase ---"
        )
        logger.info("--- Pass 5: Processing Function Calls (immediate CALLS relationships) ---")
        self._process_function_calls()

        logger.info("\n--- Analysis complete. All data created immediately in database. ---")

    def _identify_structure_nodes_only(self) -> None:
        """First pass: Walks the directory to find and create packages and folders (nodes only)."""
        for root_str, dirs, _ in os.walk(self.repo_path, topdown=True):
            dirs[:] = [d for d in dirs if d not in self.ignore_dirs]
            root = Path(root_str)
            relative_root = root.relative_to(self.repo_path)

            # Check if this directory is a package for any supported language
            is_package = False
            package_indicators = set()

            # Collect package indicators from all language configs
            for lang_name, lang_queries in self.queries.items():
                lang_config = lang_queries["config"]
                package_indicators.update(lang_config.package_indicators)

            # Check if any package indicator exists
            for indicator in package_indicators:
                if (root / indicator).exists():
                    is_package = True
                    break

            if is_package:
                package_qn = ".".join([self.project_name] + list(relative_root.parts))
                self.structural_elements[relative_root] = package_qn
                logger.info(f"  Identified Package: {package_qn}")
                self.ingestor.create_node_immediate(
                    "Package",
                    {
                        "qualified_name": package_qn,
                        "name": root.name,
                        "path": str(relative_root),
                    },
                )
            elif root != self.repo_path:
                self.structural_elements[relative_root] = None  # Mark as folder
                logger.info(f"  Identified Folder: '{relative_root}'")
                self.ingestor.create_node_immediate(
                    "Folder", {"path": str(relative_root), "name": root.name}
                )

    def _create_structural_relationships(self) -> None:
        """Create relationships between Project/Package/Folder nodes."""
        for relative_root, container_qn in self.structural_elements.items():
            parent_rel_path = relative_root.parent
            parent_container_qn = self.structural_elements.get(parent_rel_path)
            
            if container_qn:  # This is a Package
                parent_label, parent_key, parent_val = (
                    ("Project", "name", self.project_name)
                    if parent_rel_path == Path(".")
                    else ("Package", "qualified_name", parent_container_qn)
                )
                self.ingestor.create_relationship_immediate(
                    (parent_label, parent_key, parent_val),
                    "CONTAINS_PACKAGE",
                    ("Package", "qualified_name", container_qn),
                )
            else:  # This is a Folder
                parent_label, parent_key, parent_val = (
                    ("Project", "name", self.project_name)
                    if parent_rel_path == Path(".")
                    else (
                        ("Package", "qualified_name", parent_container_qn)
                        if parent_container_qn
                        else ("Folder", "path", str(parent_rel_path))
                    )
                )
                self.ingestor.create_relationship_immediate(
                    (parent_label, parent_key, parent_val),
                    "CONTAINS_FOLDER",
                    ("Folder", "path", str(relative_root)),
                )

    def _identify_structure(self) -> None:
        """DEPRECATED: Use _identify_structure_nodes_only() and _create_structural_relationships() instead."""
        # Keep for backward compatibility but not used in new flow
        pass

    def _process_files(self) -> None:
        """Second pass: Walks the directory, parses files, and caches their ASTs."""
        for root_str, dirs, files in os.walk(self.repo_path, topdown=True):
            dirs[:] = [d for d in dirs if d not in self.ignore_dirs]
            root = Path(root_str)
            relative_root = root.relative_to(self.repo_path)
            parent_container_qn = self.structural_elements.get(relative_root)

            parent_label, parent_key, parent_val = (
                ("Package", "qualified_name", parent_container_qn)
                if parent_container_qn
                else (
                    ("Folder", "path", str(relative_root))
                    if relative_root != Path(".")
                    else ("Project", "name", self.project_name)
                )
            )

            for file_name in files:
                filepath = root / file_name
                relative_filepath = str(filepath.relative_to(self.repo_path))

                # Create generic File node for all files
                self.ingestor.create_node_immediate(
                    "File",
                    {
                        "path": relative_filepath,
                        "name": file_name,
                        "extension": filepath.suffix,
                    },
                )
                # Store file relationship for immediate creation later  
                self.file_relationships.append((
                    (parent_label, parent_key, parent_val),
                    "CONTAINS_FILE",
                    ("File", "path", relative_filepath)
                ))

                # Check if this file type is supported for parsing
                lang_config = get_language_config(filepath.suffix)
                if lang_config and lang_config.name in self.parsers:
                    self.parse_and_ingest_file(filepath, lang_config.name)
                elif file_name == "pyproject.toml":
                    self._parse_dependencies(filepath)

    def _process_files_nodes_only(self) -> None:
        """Second pass: Walks the directory, processes files, and creates nodes only."""
        # Store file relationship data for later processing
        self.file_relationships = []
        self.definition_relationships = []
        
        for root_str, dirs, files in os.walk(self.repo_path, topdown=True):
            dirs[:] = [d for d in dirs if d not in self.ignore_dirs]
            root = Path(root_str)
            relative_root = root.relative_to(self.repo_path)
            parent_container_qn = self.structural_elements.get(relative_root)

            parent_label, parent_key, parent_val = (
                ("Package", "qualified_name", parent_container_qn)
                if parent_container_qn
                else (
                    ("Folder", "path", str(relative_root))
                    if relative_root != Path(".")
                    else ("Project", "name", self.project_name)
                )
            )

            for file_name in files:
                filepath = root / file_name
                relative_filepath = str(filepath.relative_to(self.repo_path))

                # Create generic File node for all files
                self.ingestor.create_node_immediate(
                    "File",
                    {
                        "path": relative_filepath,
                        "name": file_name,
                        "extension": filepath.suffix,
                    },
                )
                
                # Store file relationship for later
                self.file_relationships.append((
                    (parent_label, parent_key, parent_val),
                    "CONTAINS_FILE",
                    ("File", "path", relative_filepath)
                ))

                # Check if this file type is supported for parsing
                lang_config = get_language_config(filepath.suffix)
                if lang_config and lang_config.name in self.parsers:
                    self.parse_and_ingest_file_nodes_only(filepath, lang_config.name)
                elif file_name == "pyproject.toml":
                    self._parse_dependencies_nodes_only(filepath)

    def _create_definition_relationships(self) -> None:
        """Create all file and definition relationships after nodes exist."""
        # Create file relationships immediately
        for from_node, rel_type, to_node in self.file_relationships:
            try:
                self.ingestor.create_relationship_immediate(from_node, rel_type, to_node)
            except Exception as e:
                logger.error(f"✗ Failed to create {rel_type} relationship: {e}")
        
        # Create definition relationships immediately
        for from_node, rel_type, to_node, properties in self.definition_relationships:
            try:
                self.ingestor.create_relationship_immediate(from_node, rel_type, to_node, properties)
            except Exception as e:
                logger.error(f"✗ Failed to create {rel_type} relationship: {e}")

    def _get_docstring(self, node: Node) -> str:
        """Extracts the docstring from a function or class node's body."""
        body_node = node.child_by_field_name("body")
        if not body_node or not body_node.children:
            return ""
        first_statement = body_node.children[0]
        if (
            first_statement.type == "expression_statement"
            and first_statement.children[0].type == "string"
        ):
            text = first_statement.children[0].text
            if text is not None:
                return text.decode("utf-8").strip("'\" \n")  # type: ignore[no-any-return]
        return ""

    def parse_and_ingest_file(self, file_path: Path, language: str) -> None:
        """
        Parses a file, ingests its structure and definitions,
        and caches the AST for the next pass.
        """
        if isinstance(file_path, str):
            file_path = Path(file_path)
        relative_path = file_path.relative_to(self.repo_path)
        relative_path_str = str(relative_path)
        logger.info(f"Parsing and Caching AST for {language}: {relative_path_str}")

        try:
            # Check if language is supported
            if language not in self.parsers or language not in self.queries:
                logger.warning(f"Unsupported language '{language}' for {file_path}")
                return

            source_bytes = file_path.read_bytes()
            parser = self.parsers[language]
            tree = parser.parse(source_bytes)
            root_node = tree.root_node

            # Cache the parsed AST for the function call pass
            self.ast_cache[file_path] = (root_node, language)

            module_qn = ".".join(
                [self.project_name] + list(relative_path.with_suffix("").parts)
            )
            if file_path.name == "__init__.py":
                module_qn = ".".join(
                    [self.project_name] + list(relative_path.parent.parts)
                )

            self.ingestor.create_node_immediate(
                "Module",
                {
                    "qualified_name": module_qn,
                    "name": file_path.name,
                    "path": relative_path_str,
                },
            )

            # Link Module to its parent Package/Folder
            parent_rel_path = relative_path.parent
            parent_container_qn = self.structural_elements.get(parent_rel_path)
            parent_label, parent_key, parent_val = (
                ("Package", "qualified_name", parent_container_qn)
                if parent_container_qn
                else (
                    ("Folder", "path", str(parent_rel_path))
                    if parent_rel_path != Path(".")
                    else ("Project", "name", self.project_name)
                )
            )
            # Store for immediate creation in Pass 2b
            self.definition_relationships.append((
                (parent_label, parent_key, parent_val),
                "CONTAINS_MODULE", 
                ("Module", "qualified_name", module_qn),
                None
            ))

            self._ingest_top_level_functions(root_node, module_qn, language, relative_path_str)
            self._ingest_classes_and_methods(root_node, module_qn, language, relative_path_str)
            self._ingest_interfaces_and_methods(root_node, module_qn, language, relative_path_str)

        except Exception as e:
            logger.error(f"Failed to parse or ingest {file_path}: {e}")

    def parse_and_ingest_file_nodes_only(self, file_path: Path, language: str) -> None:
        """
        Parses a file, creates nodes only, and caches the AST for the next pass.
        Relationships are stored for later creation.
        """
        if isinstance(file_path, str):
            file_path = Path(file_path)
        relative_path = file_path.relative_to(self.repo_path)
        relative_path_str = str(relative_path)
        logger.info(f"Parsing and Caching AST for {language}: {relative_path_str}")

        try:
            # Check if language is supported
            if language not in self.parsers or language not in self.queries:
                logger.warning(f"Unsupported language '{language}' for {file_path}")
                return

            source_bytes = file_path.read_bytes()
            parser = self.parsers[language]
            tree = parser.parse(source_bytes)
            root_node = tree.root_node

            # Cache the parsed AST for the function call pass
            self.ast_cache[file_path] = (root_node, language)

            module_qn = ".".join(
                [self.project_name] + list(relative_path.with_suffix("").parts)
            )
            if file_path.name == "__init__.py":
                module_qn = ".".join(
                    [self.project_name] + list(relative_path.parent.parts)
                )

            self.ingestor.create_node_immediate(
                "Module",
                {
                    "qualified_name": module_qn,
                    "name": file_path.name,
                    "path": relative_path_str,
                },
            )

            # Store Module relationship for later
            parent_rel_path = relative_path.parent
            parent_container_qn = self.structural_elements.get(parent_rel_path)
            parent_label, parent_key, parent_val = (
                ("Package", "qualified_name", parent_container_qn)
                if parent_container_qn
                else (
                    ("Folder", "path", str(parent_rel_path))
                    if parent_rel_path != Path(".")
                    else ("Project", "name", self.project_name)
                )
            )
            self.definition_relationships.append((
                (parent_label, parent_key, parent_val),
                "CONTAINS_MODULE",
                ("Module", "qualified_name", module_qn),
                None
            ))

            self._ingest_top_level_functions_nodes_only(root_node, module_qn, language, relative_path_str)
            self._ingest_classes_and_methods_nodes_only(root_node, module_qn, language, relative_path_str)
            self._ingest_interfaces_and_methods_nodes_only(root_node, module_qn, language, relative_path_str)

        except Exception as e:
            logger.error(f"Failed to parse or ingest {file_path}: {e}")

    def _parse_dependencies_nodes_only(self, filepath: Path) -> None:
        """Parse dependencies and create nodes only, store relationships for later."""
        logger.info(f"  Parsing pyproject.toml: {filepath}")
        try:
            data = toml.load(filepath)
            deps = (data.get("tool", {}).get("poetry", {}).get("dependencies", {})) or {
                dep.split(">=")[0].split("==")[0].strip(): dep
                for dep in data.get("project", {}).get("dependencies", [])
            }
            for dep_name, dep_spec in deps.items():
                if dep_name.lower() == "python":
                    continue
                # logger.info(f"    Found dependency: {dep_name} (spec: {dep_spec})")
                self.ingestor.create_node_immediate("ExternalPackage", {"name": dep_name})
                self.definition_relationships.append((
                    ("Project", "name", self.project_name),
                    "DEPENDS_ON_EXTERNAL",
                    ("ExternalPackage", "name", dep_name),
                    {"version_spec": str(dep_spec)}
                ))
        except Exception as e:
            logger.error(f"    Error parsing {filepath}: {e}")

    def _execute_query(self, query, node):
        """Execute a tree-sitter query using QueryCursor."""
        cursor = QueryCursor(query)
        captures_dict = {}
        # cursor.matches returns tuples of (pattern_index, captures_dict)
        for pattern_index, captures in cursor.matches(node):
            for capture_name, nodes in captures.items():
                if capture_name not in captures_dict:
                    captures_dict[capture_name] = []
                captures_dict[capture_name].extend(nodes)
        return captures_dict

    def _ingest_top_level_functions(
        self, root_node: Node, module_qn: str, language: str, relative_path_str: str
    ) -> None:
        lang_queries = self.queries[language]
        lang_config: LanguageConfig = lang_queries["config"]

        captures = self._execute_query(lang_queries["functions"], root_node)
        func_nodes = captures.get("function", [])
        for func_node in func_nodes:
            if not isinstance(func_node, Node):
                logger.warning(
                    f"Expected Node object but got {type(func_node)}: {func_node}"
                )
                continue
            if self._is_method(func_node, lang_config):
                continue

            name_node = func_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            func_name = text.decode("utf8")
            func_qn = self._build_nested_qualified_name(
                func_node, module_qn, func_name, lang_config
            )

            if not func_qn:
                continue

            props: dict[str, Any] = {
                "qualified_name": func_qn,
                "name": func_name,
                "path": relative_path_str,
                "decorators": [],
                "start_line": func_node.start_point[0] + 1,
                "end_line": func_node.end_point[0] + 1,
                "docstring": self._get_docstring(func_node),
            }
            # logger.info(f"  Found Function: {func_name} (qn: {func_qn})")
            try:
                self.ingestor.create_node_immediate("Function", props)
            except Exception as e:
                logger.error(f"    ✗ FAILED to create Function node {func_qn}: {e}")

            self.function_registry[func_qn] = "Function"
            self.simple_name_lookup[func_name].add(func_qn)

            parent_type, parent_qn = self._determine_function_parent(
                func_node, module_qn, lang_config
            )
            # This is a legacy method - DEFINES relationship now created immediately

    def _build_nested_qualified_name(
        self,
        func_node: Node,
        module_qn: str,
        func_name: str,
        lang_config: LanguageConfig,
    ) -> str | None:
        path_parts = []
        current = func_node.parent

        if not isinstance(current, Node):
            logger.warning(
                f"Unexpected parent type for node {func_node}: {type(current)}. Skipping."
            )
            return None

        while current and current.type not in lang_config.module_node_types:
            if current.type in lang_config.function_node_types:
                if name_node := current.child_by_field_name("name"):
                    text = name_node.text
                    if text is not None:
                        path_parts.append(text.decode("utf8"))
            elif current.type in lang_config.class_node_types:
                return None  # This is a method

            current = current.parent

        path_parts.reverse()
        if path_parts:
            return f"{module_qn}.{'.'.join(path_parts)}.{func_name}"
        else:
            return f"{module_qn}.{func_name}"

    def _is_method(self, func_node: Node, lang_config: LanguageConfig) -> bool:
        current = func_node.parent
        if not isinstance(current, Node):
            return False

        while current and current.type not in lang_config.module_node_types:
            if current.type in lang_config.class_node_types:
                return True
            current = current.parent
        return False

    def _determine_function_parent(
        self, func_node: Node, module_qn: str, lang_config: LanguageConfig
    ) -> tuple[str, str]:
        current = func_node.parent
        if not isinstance(current, Node):
            return "Module", module_qn

        while current and current.type not in lang_config.module_node_types:
            if current.type in lang_config.function_node_types:
                if name_node := current.child_by_field_name("name"):
                    parent_text = name_node.text
                    if parent_text is None:
                        continue
                    parent_func_name = parent_text.decode("utf8")
                    if parent_func_qn := self._build_nested_qualified_name(
                        current, module_qn, parent_func_name, lang_config
                    ):
                        return "Function", parent_func_qn
                break

            current = current.parent

        return "Module", module_qn

    def _ingest_classes_and_methods(
        self, root_node: Node, module_qn: str, language: str, relative_path_str: str
    ) -> None:
        lang_queries = self.queries[language]

        class_captures = self._execute_query(lang_queries["classes"], root_node)
        class_nodes = class_captures.get("class", [])
        for class_node in class_nodes:
            if not isinstance(class_node, Node):
                continue
            name_node = class_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            class_name = text.decode("utf8")
            class_qn = f"{module_qn}.{class_name}"
            class_props: dict[str, Any] = {
                "qualified_name": class_qn,
                "name": class_name,
                "path": relative_path_str,
                "decorators": [],
                "start_line": class_node.start_point[0] + 1,
                "end_line": class_node.end_point[0] + 1,
                "docstring": self._get_docstring(class_node),
            }
            # logger.info(f"  Found Class: {class_name} (qn: {class_qn})")
            self.ingestor.create_node_immediate("Class", class_props)
            # Store for immediate creation in Pass 2b
            self.definition_relationships.append((
                ("Module", "qualified_name", module_qn),
                "DEFINES",
                ("Class", "qualified_name", class_qn),
                None
            ))

            body_node = class_node.child_by_field_name("body")
            if not body_node:
                continue

            method_captures = self._execute_query(lang_queries["functions"], body_node)
            method_nodes = method_captures.get("function", [])
            for method_node in method_nodes:
                if not isinstance(method_node, Node):
                    continue
                method_name_node = method_node.child_by_field_name("name")
                if not method_name_node:
                    continue
                text = method_name_node.text
                if text is None:
                    continue
                method_name = text.decode("utf8")
                method_qn = f"{class_qn}.{method_name}"
                method_props: dict[str, Any] = {
                    "qualified_name": method_qn,
                    "name": method_name,
                    "path": relative_path_str,
                    "decorators": [],
                    "start_line": method_node.start_point[0] + 1,
                    "end_line": method_node.end_point[0] + 1,
                    "docstring": self._get_docstring(method_node),
                }
                # logger.info(f"    Found Method: {method_name} (qn: {method_qn})")
                try:
                    self.ingestor.create_node_immediate("Method", method_props)
                except Exception as e:
                    logger.error(f"      ✗ FAILED to create Method node {method_qn}: {e}")

                self.function_registry[method_qn] = "Method"
                self.simple_name_lookup[method_name].add(method_qn)

                # This is a legacy method - DEFINES_METHOD relationship now created immediately

    def _ingest_top_level_functions_nodes_only(
        self, root_node: Node, module_qn: str, language: str, relative_path_str: str
    ) -> None:
        """Create function nodes only, store relationships for later."""
        lang_queries = self.queries[language]
        lang_config: LanguageConfig = lang_queries["config"]

        captures = self._execute_query(lang_queries["functions"], root_node)
        func_nodes = captures.get("function", [])
        for func_node in func_nodes:
            if not isinstance(func_node, Node):
                logger.warning(
                    f"Expected Node object but got {type(func_node)}: {func_node}"
                )
                continue
            if self._is_method(func_node, lang_config):
                continue

            name_node = func_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            func_name = text.decode("utf8")
            func_qn = self._build_nested_qualified_name(
                func_node, module_qn, func_name, lang_config
            )

            if not func_qn:
                continue

            props: dict[str, Any] = {
                "qualified_name": func_qn,
                "name": func_name,
                "path": relative_path_str,
                "decorators": [],
                "start_line": func_node.start_point[0] + 1,
                "end_line": func_node.end_point[0] + 1,
                "docstring": self._get_docstring(func_node),
            }
            # logger.info(f"  Found Function: {func_name} (qn: {func_qn})")
            try:
                self.ingestor.create_node_immediate("Function", props)
                # logger.debug(f"    ✓ Created Function node immediately: {func_qn}")
            except Exception as e:
                logger.error(f"    ✗ FAILED to create Function node {func_qn}: {e}")

            self.function_registry[func_qn] = "Function"
            self.simple_name_lookup[func_name].add(func_qn)

            # Create DEFINES relationship immediately
            parent_type, parent_qn = self._determine_function_parent(
                func_node, module_qn, lang_config
            )
            try:
                self.ingestor.create_relationship_immediate(
                    (parent_type, "qualified_name", parent_qn),
                    "DEFINES",
                    ("Function", "qualified_name", func_qn),
                    None
                )
            except Exception as e:
                logger.error(f"    ✗ FAILED to create DEFINES relationship: {e}")

    def _ingest_classes_and_methods_nodes_only(
        self, root_node: Node, module_qn: str, language: str, relative_path_str: str
    ) -> None:
        """Create class and method nodes only, store relationships for later."""
        lang_queries = self.queries[language]

        class_captures = self._execute_query(lang_queries["classes"], root_node)
        class_nodes = class_captures.get("class", [])
        for class_node in class_nodes:
            if not isinstance(class_node, Node):
                continue
            name_node = class_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            class_name = text.decode("utf8")
            class_qn = f"{module_qn}.{class_name}"
            class_props: dict[str, Any] = {
                "qualified_name": class_qn,
                "name": class_name,
                "path": relative_path_str,
                "decorators": [],
                "start_line": class_node.start_point[0] + 1,
                "end_line": class_node.end_point[0] + 1,
                "docstring": self._get_docstring(class_node),
            }
            # logger.info(f"  Found Class: {class_name} (qn: {class_qn})")
            self.ingestor.create_node_immediate("Class", class_props)
            
            # Store class relationship for later
            self.definition_relationships.append((
                ("Module", "qualified_name", module_qn),
                "DEFINES",
                ("Class", "qualified_name", class_qn),
                None
            ))

            body_node = class_node.child_by_field_name("body")
            if not body_node:
                continue

            method_captures = self._execute_query(lang_queries["functions"], body_node)
            method_nodes = method_captures.get("function", [])
            for method_node in method_nodes:
                if not isinstance(method_node, Node):
                    continue
                method_name_node = method_node.child_by_field_name("name")
                if not method_name_node:
                    continue
                text = method_name_node.text
                if text is None:
                    continue
                method_name = text.decode("utf8")
                method_qn = f"{class_qn}.{method_name}"
                method_props: dict[str, Any] = {
                    "qualified_name": method_qn,
                    "name": method_name,
                    "path": relative_path_str,
                    "decorators": [],
                    "start_line": method_node.start_point[0] + 1,
                    "end_line": method_node.end_point[0] + 1,
                    "docstring": self._get_docstring(method_node),
                }
                # logger.info(f"    Found Method: {method_name} (qn: {method_qn})")
                try:
                    self.ingestor.create_node_immediate("Method", method_props)
                except Exception as e:
                    logger.error(f"      ✗ FAILED to create Method node {method_qn}: {e}")

                self.function_registry[method_qn] = "Method"
                self.simple_name_lookup[method_name].add(method_qn)

                # Create DEFINES_METHOD relationship immediately
                try:
                    self.ingestor.create_relationship_immediate(
                        ("Class", "qualified_name", class_qn),
                        "DEFINES_METHOD",
                        ("Method", "qualified_name", method_qn),
                        None
                    )
                except Exception as e:
                    logger.error(f"      ✗ FAILED to create DEFINES_METHOD relationship: {e}")

    def _ingest_interfaces_and_methods(
        self, root_node: Node, module_qn: str, language: str, relative_path_str: str
    ) -> None:
        """Ingest interface declarations and their methods."""
        lang_queries = self.queries[language]
        
        # Check if this language supports interfaces
        if "interfaces" not in lang_queries or not lang_queries["interfaces"]:
            return

        interface_captures = self._execute_query(lang_queries["interfaces"], root_node)
        interface_nodes = interface_captures.get("interface", [])
        for interface_node in interface_nodes:
            if not isinstance(interface_node, Node):
                continue
            name_node = interface_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            interface_name = text.decode("utf8")
            interface_qn = f"{module_qn}.{interface_name}"
            interface_props: dict[str, Any] = {
                "qualified_name": interface_qn,
                "name": interface_name,
                "path": relative_path_str,
                "decorators": [],
                "start_line": interface_node.start_point[0] + 1,
                "end_line": interface_node.end_point[0] + 1,
                "docstring": self._get_docstring(interface_node),
            }
            # logger.info(f"  Found Interface: {interface_name} (qn: {interface_qn})")
            self.ingestor.create_node_immediate("Interface", interface_props)
            # Store for immediate creation in Pass 2b
            self.definition_relationships.append((
                ("Module", "qualified_name", module_qn),
                "DEFINES",
                ("Interface", "qualified_name", interface_qn),
                None
            ))

            body_node = interface_node.child_by_field_name("body")
            if not body_node:
                continue

            method_captures = self._execute_query(lang_queries["functions"], body_node)
            method_nodes = method_captures.get("function", [])
            for method_node in method_nodes:
                if not isinstance(method_node, Node):
                    continue
                method_name_node = method_node.child_by_field_name("name")
                if not method_name_node:
                    continue
                text = method_name_node.text
                if text is None:
                    continue
                method_name = text.decode("utf8")
                method_qn = f"{interface_qn}.{method_name}"
                method_props: dict[str, Any] = {
                    "qualified_name": method_qn,
                    "name": method_name,
                    "path": relative_path_str,
                    "decorators": [],
                    "start_line": method_node.start_point[0] + 1,
                    "end_line": method_node.end_point[0] + 1,
                    "docstring": self._get_docstring(method_node),
                }
                # logger.info(f"    Found Interface Method: {method_name} (qn: {method_qn})")
                try:
                    self.ingestor.create_node_immediate("Method", method_props)
                except Exception as e:
                    logger.error(f"      ✗ FAILED to create Method node {method_qn}: {e}")

                self.function_registry[method_qn] = "Method"
                self.simple_name_lookup[method_name].add(method_qn)

                # This is a legacy method - DEFINES_METHOD relationship now created immediately

    def _ingest_interfaces_and_methods_nodes_only(
        self, root_node: Node, module_qn: str, language: str, relative_path_str: str
    ) -> None:
        """Create interface and method nodes only, store relationships for later."""
        lang_queries = self.queries[language]
        
        # Check if this language supports interfaces
        if "interfaces" not in lang_queries or not lang_queries["interfaces"]:
            return

        interface_captures = self._execute_query(lang_queries["interfaces"], root_node)
        interface_nodes = interface_captures.get("interface", [])
        for interface_node in interface_nodes:
            if not isinstance(interface_node, Node):
                continue
            name_node = interface_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            interface_name = text.decode("utf8")
            interface_qn = f"{module_qn}.{interface_name}"
            interface_props: dict[str, Any] = {
                "qualified_name": interface_qn,
                "name": interface_name,
                "path": relative_path_str,
                "decorators": [],
                "start_line": interface_node.start_point[0] + 1,
                "end_line": interface_node.end_point[0] + 1,
                "docstring": self._get_docstring(interface_node),
            }
            self.ingestor.create_node_immediate("Interface", interface_props)
            
            # Store interface relationship for later
            self.definition_relationships.append((
                ("Module", "qualified_name", module_qn),
                "DEFINES",
                ("Interface", "qualified_name", interface_qn),
                None
            ))

            body_node = interface_node.child_by_field_name("body")
            if not body_node:
                continue

            method_captures = self._execute_query(lang_queries["functions"], body_node)
            method_nodes = method_captures.get("function", [])
            for method_node in method_nodes:
                if not isinstance(method_node, Node):
                    continue
                method_name_node = method_node.child_by_field_name("name")
                if not method_name_node:
                    continue
                text = method_name_node.text
                if text is None:
                    continue
                method_name = text.decode("utf8")
                method_qn = f"{interface_qn}.{method_name}"
                method_props: dict[str, Any] = {
                    "qualified_name": method_qn,
                    "name": method_name,
                    "path": relative_path_str,
                    "decorators": [],
                    "start_line": method_node.start_point[0] + 1,
                    "end_line": method_node.end_point[0] + 1,
                    "docstring": self._get_docstring(method_node),
                }
                try:
                    self.ingestor.create_node_immediate("Method", method_props)
                except Exception as e:
                    logger.error(f"      ✗ FAILED to create Method node {method_qn}: {e}")

                self.function_registry[method_qn] = "Method"
                self.simple_name_lookup[method_name].add(method_qn)

                # Create DEFINES_METHOD relationship immediately
                try:
                    self.ingestor.create_relationship_immediate(
                        ("Interface", "qualified_name", interface_qn),
                        "DEFINES_METHOD",
                        ("Method", "qualified_name", method_qn),
                        None
                    )
                except Exception as e:
                    logger.error(f"      ✗ FAILED to create DEFINES_METHOD relationship: {e}")

    def _parse_dependencies(self, filepath: Path) -> None:
        logger.info(f"  Parsing pyproject.toml: {filepath}")
        try:
            data = toml.load(filepath)
            deps = (data.get("tool", {}).get("poetry", {}).get("dependencies", {})) or {
                dep.split(">=")[0].split("==")[0].strip(): dep
                for dep in data.get("project", {}).get("dependencies", [])
            }
            for dep_name, dep_spec in deps.items():
                if dep_name.lower() == "python":
                    continue
                # logger.info(f"    Found dependency: {dep_name} (spec: {dep_spec})")
                self.ingestor.create_node_immediate("ExternalPackage", {"name": dep_name})
                # Store for immediate creation in Pass 2b
                self.definition_relationships.append((
                    ("Project", "name", self.project_name),
                    "DEPENDS_ON_EXTERNAL",
                    ("ExternalPackage", "name", dep_name),
                    {"version_spec": str(dep_spec)}
                ))
        except Exception as e:
            logger.error(f"    Error parsing {filepath}: {e}")

    def _process_function_calls(self) -> None:
        """Third pass: Process function calls using the cached ASTs."""
        for file_path, (root_node, language) in self.ast_cache.items():
            self._process_calls_in_file(file_path, root_node, language)

    def _process_calls_in_file(
        self, file_path: Path, root_node: Node, language: str
    ) -> None:
        """Process function calls in a specific file using its cached AST."""
        relative_path = file_path.relative_to(self.repo_path)
        # logger.debug(f"Processing calls in cached AST for: {relative_path}")

        try:
            module_qn = ".".join(
                [self.project_name] + list(relative_path.with_suffix("").parts)
            )
            if file_path.name == "__init__.py":
                module_qn = ".".join(
                    [self.project_name] + list(relative_path.parent.parts)
                )

            self._process_calls_in_functions(root_node, module_qn, language)
            self._process_calls_in_classes(root_node, module_qn, language)
            self._process_calls_in_interfaces(root_node, module_qn, language)

        except Exception as e:
            logger.error(f"Failed to process calls in {file_path}: {e}")

    def _process_calls_in_functions(
        self, root_node: Node, module_qn: str, language: str
    ) -> None:
        lang_queries = self.queries[language]
        lang_config: LanguageConfig = lang_queries["config"]

        captures = self._execute_query(lang_queries["functions"], root_node)
        func_nodes = captures.get("function", [])
        for func_node in func_nodes:
            if not isinstance(func_node, Node):
                continue
            if self._is_method(func_node, lang_config):
                continue

            name_node = func_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            func_name = text.decode("utf8")
            func_qn = self._build_nested_qualified_name(
                func_node, module_qn, func_name, lang_config
            )

            if func_qn:
                self._ingest_function_calls(
                    func_node, func_qn, "Function", module_qn, language
                )

    def _process_calls_in_classes(
        self, root_node: Node, module_qn: str, language: str
    ) -> None:
        lang_queries = self.queries[language]

        class_captures = self._execute_query(lang_queries["classes"], root_node)
        class_nodes = class_captures.get("class", [])
        for class_node in class_nodes:
            if not isinstance(class_node, Node):
                continue
            name_node = class_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            class_name = text.decode("utf8")
            class_qn = f"{module_qn}.{class_name}"

            body_node = class_node.child_by_field_name("body")
            if not body_node:
                continue

            method_captures = self._execute_query(lang_queries["functions"], body_node)
            method_nodes = method_captures.get("function", [])
            for method_node in method_nodes:
                if not isinstance(method_node, Node):
                    continue
                method_name_node = method_node.child_by_field_name("name")
                if not method_name_node:
                    continue
                text = method_name_node.text
                if text is None:
                    continue
                method_name = text.decode("utf8")
                method_qn = f"{class_qn}.{method_name}"

                self._ingest_function_calls(
                    method_node, method_qn, "Method", module_qn, language
                )

    def _process_calls_in_interfaces(
        self, root_node: Node, module_qn: str, language: str
    ) -> None:
        """Process function calls in interface methods."""
        lang_queries = self.queries[language]
        
        # Check if this language supports interfaces
        if "interfaces" not in lang_queries or not lang_queries["interfaces"]:
            return

        interface_captures = self._execute_query(lang_queries["interfaces"], root_node)
        interface_nodes = interface_captures.get("interface", [])
        for interface_node in interface_nodes:
            if not isinstance(interface_node, Node):
                continue
            name_node = interface_node.child_by_field_name("name")
            if not name_node:
                continue
            text = name_node.text
            if text is None:
                continue
            interface_name = text.decode("utf8")
            interface_qn = f"{module_qn}.{interface_name}"

            body_node = interface_node.child_by_field_name("body")
            if not body_node:
                continue

            method_captures = self._execute_query(lang_queries["functions"], body_node)
            method_nodes = method_captures.get("function", [])
            for method_node in method_nodes:
                if not isinstance(method_node, Node):
                    continue
                method_name_node = method_node.child_by_field_name("name")
                if not method_name_node:
                    continue
                text = method_name_node.text
                if text is None:
                    continue
                method_name = text.decode("utf8")
                method_qn = f"{interface_qn}.{method_name}"

                self._ingest_function_calls(
                    method_node, method_qn, "Method", module_qn, language
                )

    def _get_call_target_name(self, call_node: Node) -> str | None:
        """Extracts the name of the function or method being called."""
        # For 'call' in Python and 'call_expression' in JS/TS
        if func_child := call_node.child_by_field_name("function"):
            if func_child.type == "identifier":
                text = func_child.text
                if text is not None:
                    return text.decode("utf8")  # type: ignore[no-any-return]
            # Python: obj.method() -> attribute
            elif func_child.type == "attribute":
                if attr_child := func_child.child_by_field_name("attribute"):
                    text = attr_child.text
                    if text is not None:
                        return text.decode("utf8")  # type: ignore[no-any-return]
            # JS/TS: obj.method() -> member_expression
            elif func_child.type == "member_expression":
                if prop_child := func_child.child_by_field_name("property"):
                    text = prop_child.text
                    if text is not None:
                        return text.decode("utf8")  # type: ignore[no-any-return]

        # For 'method_invocation' in Java
        if name_node := call_node.child_by_field_name("name"):
            text = name_node.text
            if text is not None:
                return text.decode("utf8")  # type: ignore[no-any-return]

        return None

    def _ingest_function_calls(
        self,
        caller_node: Node,
        caller_qn: str,
        caller_type: str,
        module_qn: str,
        language: str,
    ) -> None:
        calls_query = self.queries[language].get("calls")
        if not calls_query:
            return

        call_captures = self._execute_query(calls_query, caller_node)
        call_nodes = call_captures.get("call", [])
        for call_node in call_nodes:
            if not isinstance(call_node, Node):
                continue
            call_name = self._get_call_target_name(call_node)
            if not call_name:
                continue

            callee_info = self._resolve_function_call(call_name, module_qn)
            if not callee_info:
                continue

            callee_type, callee_qn = callee_info
            # logger.debug(
            #     f"      Found call from {caller_qn} to {call_name} (resolved as {callee_type}:{callee_qn})"
            # )

            try:
                self.ingestor.create_relationship_immediate(
                    (caller_type, "qualified_name", caller_qn),
                    "CALLS",
                    (callee_type, "qualified_name", callee_qn),
                    None
                )
                # logger.debug(f"      ✓ Created CALLS relationship: {caller_type}.{caller_qn} -> {callee_type}.{callee_qn}")
            except Exception as e:
                logger.error(f"      ✗ FAILED to create CALLS relationship from {caller_qn} to {callee_qn}: {e}")

    def _resolve_function_call(
        self, call_name: str, module_qn: str
    ) -> tuple[str, str] | None:
        # First, try to resolve with fully qualified names
        possible_qns = [
            f"{module_qn}.{call_name}",
            f"{self.project_name}.{call_name}",
            (
                f"{'.'.join(module_qn.split('.')[:-1])}.{call_name}"
                if "." in module_qn
                else None
            ),
        ]
        possible_qns = [qn for qn in possible_qns if qn]

        for qn in possible_qns:
            if qn in self.function_registry:
                return self.function_registry[qn], qn

        # If not found, use the simple name lookup as a fallback
        if call_name in self.simple_name_lookup:
            # This is a simplification.
            for registered_qn in self.simple_name_lookup[call_name]:
                if self._is_likely_same_function(call_name, registered_qn, module_qn):
                    return self.function_registry[registered_qn], registered_qn

        return None

    # TODO: (VA) This is a hack to resolve function calls. We need to improve this.
    def _is_likely_same_function(
        self, call_name: str, registered_qn: str, caller_module_qn: str
    ) -> bool:
        if len(call_name) > 10 or "_" in call_name:
            return True

        caller_parts = caller_module_qn.split(".")
        registered_parts = registered_qn.split(".")

        if len(caller_parts) >= 2 and len(registered_parts) >= 2:
            if caller_parts[:2] == registered_parts[:2]:
                return True

        return False