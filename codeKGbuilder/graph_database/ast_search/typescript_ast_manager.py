import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .ast_utils import method_decorator

# Import Tree-sitter components
try:
    from tree_sitter import Language, Parser, Node
    from tree_sitter_typescript import language_typescript as typescript_language_so
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False
    print("⚠️ Tree-sitter TypeScript not available, falling back to basic parsing")


class TypeScriptAstManager:
    """TypeScript AST Manager for analyzing inheritance, imports, and method relationships based on existing Graph data."""

    def __init__(self, project_path: str, task_id: str, graph_interface):
        self.project_path = project_path
        self.root_path = project_path
        self.task_id = task_id
        self.class_inherited = {}  # {child_class: [parent_classes]}
        self.processed_relations = set()
        self.visited = []
        
        # Use Neo4jIngestor interface
        self.ingestor = graph_interface
        
        # Initialize Tree-sitter parser
        self.parser = None
        self.typescript_language = None
        if TREE_SITTER_AVAILABLE:
            try:
                self.typescript_language = Language(typescript_language_so())
                self.parser = Parser(self.typescript_language)
                print("✅ Tree-sitter TypeScript parser initialized successfully")
            except Exception as e:
                print(f"⚠️ Failed to initialize Tree-sitter TypeScript parser: {e}")
                self.parser = None

    def _execute_query(self, query, parameters=None):
        """Execute query using Neo4j driver."""
        return self.ingestor.driver.session().run(query, parameters or {}).data()

    def get_typescript_files(self, directory: str) -> List[str]:
        """Get all TypeScript files in a directory recursively."""
        ts_files = []
        for root, dirs, files in os.walk(directory):
            # Skip common build/target directories
            dirs[:] = [d for d in dirs if d not in {'node_modules', 'dist', 'build', '.git', '.next', 'coverage'}]
            for file in files:
                if file.endswith(('.ts', '.tsx')):
                    ts_files.append(os.path.join(root, file))
        return ts_files

    def get_existing_typescript_classes(self) -> Dict[str, str]:
        """Get all existing TypeScript classes from Graph database."""
        query = """
        MATCH (c)
        WHERE 'Class' IN labels(c) OR 'Interface' IN labels(c)
        RETURN c.qualified_name as qualified_name, labels(c) as labels, c.name as name
        """
        response = self._execute_query(query)
        
        classes = {}
        if response:
            for record in response:
                qualified_name = record['qualified_name']
                labels = record['labels']
                name = record['name']
                if qualified_name:
                    label = 'Interface' if 'Interface' in labels else 'Class'
                    classes[qualified_name] = label
        
        print(f"📊 Found {len(classes)} existing TypeScript classes/interfaces in Graph")
        return classes

    def parse_typescript_file_imports(self, file_path: str) -> List[Dict[str, any]]:
        """Parse import statements from TypeScript file using Tree-sitter."""
        imports = []
        if not self.parser:
            print(f"⚠️ Tree-sitter not available, skipping imports for {file_path}")
            return imports
            
        try:
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            # Find import declarations and export statements
            for child in root_node.children:
                if child.type == "import_statement":
                    import_info = self._parse_import_statement(child)
                    if import_info:
                        imports.extend(import_info)
                elif child.type == "export_statement":
                    # Handle re-exports
                    export_info = self._parse_export_statement(child)
                    if export_info:
                        imports.extend(export_info)
            
        except Exception as e:
            print(f"⚠️ Error parsing imports from {file_path}: {e}")
        return imports

    def _parse_import_statement(self, import_node: 'Node') -> List[Dict[str, any]]:
        """Parse a single import statement node."""
        imports = []
        source_path = None
        import_clause = None
        
        for child in import_node.children:
            if child.type == "import_clause":
                import_clause = child
            elif child.type == "string":
                # Get the import source path
                source_text = child.text.decode('utf-8')
                source_path = source_text.strip('"\'')
        
        if source_path and import_clause:
            # Parse different import types
            imported_items = self._parse_import_clause(import_clause)
            for item in imported_items:
                imports.append({
                    'type': item['type'],
                    'name': item['name'],
                    'alias': item.get('alias'),
                    'source': source_path
                })
        return imports

    def _parse_import_clause(self, import_clause: 'Node') -> List[Dict[str, any]]:
        """Parse import clause to extract imported items."""
        imports = []
        
        for child in import_clause.children:
            if child.type == "identifier":
                # Default import: import Foo from './foo'
                imports.append({
                    'type': 'default',
                    'name': child.text.decode('utf-8')
                })
            elif child.type == "namespace_import":
                # Namespace import: import * as foo from './foo'
                for grandchild in child.children:
                    if grandchild.type == "identifier":
                        imports.append({
                            'type': 'namespace',
                            'name': '*',
                            'alias': grandchild.text.decode('utf-8')
                        })
            elif child.type == "named_imports":
                # Named imports: import { Foo, Bar as Baz } from './foo'
                named_items = self._parse_named_imports(child)
                imports.extend(named_items)
        return imports

    def _parse_named_imports(self, named_imports: 'Node') -> List[Dict[str, any]]:
        """Parse named imports from named_imports node."""
        imports = []
        
        for child in named_imports.children:
            if child.type == "import_specifier":
                name = None
                alias = None
                
                for grandchild in child.children:
                    if grandchild.type == "identifier":
                        if name is None:
                            name = grandchild.text.decode('utf-8')
                        else:
                            alias = grandchild.text.decode('utf-8')
                
                if name:
                    import_item = {
                        'type': 'named',
                        'name': name,
                        'alias': alias
                    }
                    imports.append(import_item)
        return imports

    def _parse_export_statement(self, export_node: 'Node') -> List[Dict[str, any]]:
        """Parse export statement for re-exports."""
        exports = []
        source_path = None
        
        for child in export_node.children:
            if child.type == "string_literal":
                source_text = child.text.decode('utf-8')
                source_path = source_text.strip('"\'')
                break
        
        if source_path:
            # This is a re-export, treat as import
            exports.append({
                'type': 'reexport',
                'name': '*',
                'source': source_path
            })
        
        return exports

    def get_typescript_dotted_name(self, file_path: str) -> str:
        """Convert TypeScript file path to dotted name."""
        # Remove the root path prefix
        rest = file_path[len(self.project_path):]
        # Remove leading path separator if present
        if rest.startswith(os.path.sep):
            rest = rest[1:]
        # Remove .ts/.tsx extension
        if rest.endswith(('.ts', '.tsx')):
            rest = rest.rsplit('.', 1)[0]
        # Split by path separator and filter empty strings
        split = [s for s in rest.split(os.path.sep) if s != '']
        return '.'.join(split)

    def parse_typescript_file_inheritance(self, file_path: str) -> List[Tuple[str, str, str]]:
        """Parse inheritance relationships from TypeScript file using Tree-sitter."""
        inheritance_relations = []
        if not self.parser:
            print(f"⚠️ Tree-sitter not available, skipping inheritance for {file_path}")
            return inheritance_relations
            
        try:
            print(f"    📖 Reading file: {file_path}")
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            print(f"    🌳 AST root node type: {root_node.type}")
            print(f"    🌳 AST has {len(root_node.children)} top-level children")
            
            # Extract inheritance relationships
            inheritance_relations.extend(self._extract_typescript_inheritance(root_node, file_path))
            print(f"    🔍 Extracted {len(inheritance_relations)} inheritance relationships")
                        
        except Exception as e:
            print(f"⚠️ Error parsing inheritance from {file_path}: {e}")
        
        return inheritance_relations

    def _extract_typescript_inheritance(self, node: 'Node', file_path: str) -> List[Tuple[str, str, str]]:
        """Extract inheritance relationships by manually traversing the AST."""
        relationships = []
        
        def traverse_node(current_node):
            
            # Look for class declarations (both regular and abstract)
            if current_node.type in ["class_declaration", "abstract_class_declaration"]:
                print(f"      🎯 Found class node: {current_node.type}")
                class_name = None
                extends_class = None
                implements_interfaces = []
                
                print(f"      📋 Class has {len(current_node.children)} children:")
                for i, child in enumerate(current_node.children):
                    print(f"        [{i}] {child.type}: {child.text.decode('utf-8')[:50] if hasattr(child, 'text') else 'N/A'}")
                
                # Parse class declaration children
                for child in current_node.children:
                    if child.type == "type_identifier":
                        class_name = child.text.decode("utf-8")
                        print(f"      📝 Class name: {class_name}")
                    elif child.type == "class_heritage":
                        print(f"      🧬 Found class_heritage node with {len(child.children)} children")
                        # Parse extends and implements
                        for heritage_child in child.children:
                            print(f"        Heritage child: {heritage_child.type}")
                            if heritage_child.type == "extends_clause":
                                print(f"        🔗 Found extends_clause")
                                for extends_child in heritage_child.children:
                                    print(f"          Extends child: {extends_child.type}")
                                    if extends_child.type in ["type_identifier", "identifier"]:
                                        extends_class = extends_child.text.decode("utf-8")
                                        print(f"          📝 Extends: {extends_class}")
                                        break
                            elif heritage_child.type == "implements_clause":
                                print(f"        🔗 Found implements_clause")
                                # Find all implemented interfaces
                                for impl_child in heritage_child.children:
                                    print(f"          Implements child: {impl_child.type}")
                                    if impl_child.type in ["type_identifier", "identifier"]:
                                        interface_name = impl_child.text.decode("utf-8")
                                        implements_interfaces.append(interface_name)
                                        print(f"          📝 Implements: {interface_name}")
                
                if class_name:
                    # Build qualified name
                    project_name = Path(self.project_path).name
                    module_dotted_name = self.get_typescript_dotted_name(file_path)
                    
                    if module_dotted_name:
                        child_qualified = f"{project_name}.{module_dotted_name}.{class_name}"
                    else:
                        child_qualified = f"{project_name}.{class_name}"
                    
                    # Add extends relationship
                    if extends_class:
                        relationships.append((child_qualified, extends_class, "INHERITS"))
                        print(f"  🔗 Found inheritance: {class_name} extends {extends_class}")
                    
                    # Add implements relationships
                    for interface_name in implements_interfaces:
                        relationships.append((child_qualified, interface_name, "IMPLEMENTS"))
            
            # Look for interface declarations
            elif current_node.type == "interface_declaration":
                interface_name = None
                extends_interfaces = []
                
                for child in current_node.children:
                    if child.type == "type_identifier":
                        interface_name = child.text.decode("utf-8")
                    elif child.type == "extends_clause":
                        # Interface extends other interfaces
                        for extends_child in child.children:
                            if extends_child.type == "type_identifier":
                                parent_interface = extends_child.text.decode("utf-8")
                                extends_interfaces.append(parent_interface)
                
                if interface_name:
                    # Build qualified name
                    project_name = Path(self.project_path).name
                    module_dotted_name = self.get_typescript_dotted_name(file_path)
                    
                    if module_dotted_name:
                        interface_qualified = f"{project_name}.{module_dotted_name}.{interface_name}"
                    else:
                        interface_qualified = f"{project_name}.{interface_name}"
                    
                    # Add interface inheritance relationships
                    for parent_interface in extends_interfaces:
                        relationships.append((interface_qualified, parent_interface, "INHERITS"))
                        print(f"  🔗 Found interface inheritance: {interface_name} extends {parent_interface}")
            
            # Recursively traverse children
            for child in current_node.children:
                traverse_node(child)
        
        traverse_node(node)
        return relationships

    def map_typescript_import_to_qualified_name(self, import_info: Dict[str, any], known_classes: Dict[str, str], current_file: str = None) -> Optional[str]:
        """Map a TypeScript import to codebase qualified name."""
        import_name = import_info['name']
        source_path = import_info['source']
        
        # Handle relative imports first
        if source_path.startswith('./') or source_path.startswith('../'):
            if current_file:
                # Convert relative path to absolute path using pathlib
                current_file_path = Path(current_file)
                target_file_path = (current_file_path.parent / (source_path + '.ts')).resolve()
                
                # Convert absolute path to qualified name
                target_qualified_name = self.get_typescript_dotted_name(str(target_file_path))
                
                if target_qualified_name:
                    # Build the full qualified class name
                    project_name = Path(self.project_path).name
                    full_qualified_name = f"{project_name}.{target_qualified_name}.{import_name}"
                    
                    # Check if this qualified name exists
                    if full_qualified_name in known_classes:
                        return full_qualified_name
            
            # Fallback: match by class name
            for qname in known_classes.keys():
                if qname.endswith('.' + import_name):
                    return qname
            return None
        
        # For absolute imports, try to match against known classes
        candidates = []
        
        # Look for classes that match the import name
        for qname in known_classes.keys():
            qname_parts = qname.split('.')
            if len(qname_parts) >= 1:
                class_name = qname_parts[-1]
                if class_name == import_name or (import_info.get('alias') and class_name == import_info['alias']):
                    candidates.append(qname)
        
        if len(candidates) == 1:
            return candidates[0]
        elif len(candidates) > 1:
            # Multiple candidates - use first one
            return candidates[0]
        
        return None

    def resolve_class_name_to_qualified(self, class_name: str, known_classes: Dict[str, str]) -> Optional[str]:
        """Resolve a simple class name to fully qualified name using known classes."""
        # If already qualified, return as-is
        if '.' in class_name and class_name in known_classes:
            return class_name
        
        # Find matching qualified names
        candidates = [qualified for qualified in known_classes.keys() 
                     if qualified.endswith('.' + class_name)]
        
        if len(candidates) == 1:
            return candidates[0]
        elif len(candidates) > 1:
            print(f"⚠️ Multiple candidates for {class_name}: {candidates}, using first")
            return candidates[0]
        
        return None

    def get_all_methods_of_class(self, class_qualified_name: str):
        """Get all methods defined by a class."""
        query = f"""
        MATCH (c {{qualified_name: '{class_qualified_name}'}})-[r:DEFINES_METHOD]->(m)
        RETURN m.qualified_name as qualified_name, m.name as name, type(r) as relationship_type
        """
        response = self._execute_query(query)
        if response:
            methods = [(record['qualified_name'], record['name'], record['relationship_type']) 
                      for record in response]
            return methods
        return None

    def check_existing_method_in_class(self, class_qualified_name: str, method_name: str):
        """Check if a method already exists in a class."""
        query = f"""
        MATCH (c {{qualified_name: '{class_qualified_name}'}})-[r:DEFINES_METHOD]->(m {{name: '{method_name}'}})
        RETURN m.qualified_name as qualified_name
        """
        response = self._execute_query(query)
        if response:
            return [record['qualified_name'] for record in response]
        return None

    def create_import_relationship_with_label(self, source_class: str, source_label: str, target_class: str, target_label: str):
        """Create IMPORT relationship between classes/interfaces with correct labels."""
        try:
            self.ingestor.ensure_relationship_batch(
                (source_label, "qualified_name", source_class),
                "IMPORT",
                (target_label, "qualified_name", target_class),
                properties={'association_type': target_label}
            )
            return True
        except Exception as e:
            print(f"⚠️ Error creating import relationship: {e}")
            return False
    
    def create_import_relationship(self, source_class: str, target_class: str, target_label: str):
        """Create IMPORT relationship between classes."""
        try:
            self.ingestor.ensure_relationship_batch(
                ("Class", "qualified_name", source_class),
                "IMPORT",
                (target_label, "qualified_name", target_class),
                properties={'association_type': target_label}
            )
            return True
        except Exception as e:
            print(f"⚠️ Error creating import relationship: {e}")
            return False

    def create_inheritance_relationship(self, child_class: str, parent_class: str, relationship_type: str):
        """Create INHERITS/IMPLEMENTS relationship."""
        print(f"    🔗 Creating {relationship_type} relationship: {child_class} -> {parent_class}")
        
        try:
            # For IMPLEMENTS, try Interface first, then fallback to Class if not found
            if relationship_type == "IMPLEMENTS":
                try:
                    print(f"    🔄 Trying IMPLEMENTS as Interface first...")
                    self.ingestor.ensure_relationship_batch(
                        ("Class", "qualified_name", child_class),
                        relationship_type,
                        ("Interface", "qualified_name", parent_class),
                    )
                    print(f"    ✅ Successfully created IMPLEMENTS relationship to Interface")
                    return True
                except Exception as e:
                    # Fallback to Class label
                    print(f"    ⚠️ Interface {parent_class} not found ({e}), trying as Class")
                    self.ingestor.ensure_relationship_batch(
                        ("Class", "qualified_name", child_class),
                        relationship_type,
                        ("Class", "qualified_name", parent_class),
                    )
                    print(f"    ✅ Successfully created IMPLEMENTS relationship to Class")
                    return True
            else:
                # For INHERITS, always try Class first
                print(f"    🔄 Creating INHERITS relationship between Classes...")
                self.ingestor.ensure_relationship_batch(
                    ("Class", "qualified_name", child_class),
                    relationship_type,
                    ("Class", "qualified_name", parent_class),
                )
                print(f"    ✅ Successfully created INHERITS relationship")
                return True
        except Exception as e:
            print(f"    ❌ Error creating {relationship_type} relationship: {e}")
            return False

    def propagate_inherited_methods(self, child_class: str, parent_class: str):
        """Propagate methods from parent class to child class."""
        relation_key = (child_class, parent_class)
        if relation_key in self.processed_relations:
            return
        self.processed_relations.add(relation_key)

        parent_methods = self.get_all_methods_of_class(parent_class)
        if not parent_methods:
            return
        
        methods_propagated = 0
        for method_qualified_name, method_name, _ in parent_methods:
            # Check if method is overridden in child class
            existing_methods = self.check_existing_method_in_class(child_class, method_name)
            
            if not existing_methods:
                # Inherit the method
                try:
                    self.ingestor.ensure_relationship_batch(
                        ("Class", "qualified_name", child_class),
                        "DEFINES_METHOD",
                        ("Method", "qualified_name", method_qualified_name),
                    )
                    methods_propagated += 1
                except Exception:
                    pass

        if methods_propagated > 0:
            print(f"  ⚡ Propagated {methods_propagated} methods from {parent_class} to {child_class}")

        # Recursively process grandparent classes
        if parent_class in self.class_inherited:
            grandparents = self.class_inherited[parent_class]
            for grandparent_class in grandparents:
                self.propagate_inherited_methods(child_class, grandparent_class)

    def run(self, typescript_files: Optional[List[str]] = None):
        """Run TypeScript deep analysis."""
        self._run(typescript_files)

    @method_decorator
    def _run(self, typescript_files: Optional[List[str]] = None):
        """Main execution method for TypeScript deep analysis."""
        if typescript_files is None:
            typescript_files = self.get_typescript_files(self.project_path)

        print(f"🔍 Starting TypeScript deep analysis for {len(typescript_files)} files...")

        # Get existing classes from Graph database
        known_classes = self.get_existing_typescript_classes()
        if not known_classes:
            print("⚠️ No existing TypeScript classes found in Graph. Skipping TypeScript deep analysis.")
            return

        # Phase 1: Build import relationships
        print("📦 Phase 1: Analyzing import relationships...")
        import_count = 0
        for ts_file in typescript_files:
            if ts_file in self.visited:
                continue
            self.visited.append(ts_file)

            # Get current class/interface from the file
            project_name = Path(self.project_path).name
            module_dotted_name = self.get_typescript_dotted_name(ts_file)
            
            # Find matching classes for this file
            file_classes = []
            for qname in known_classes.keys():
                if module_dotted_name and module_dotted_name in qname:
                    file_classes.append(qname)
            
            if not file_classes:
                continue

            imports = self.parse_typescript_file_imports(ts_file)
            
            for current_class in file_classes:
                for import_info in imports:
                    target_qualified = self.map_typescript_import_to_qualified_name(import_info, known_classes, ts_file)
                    if target_qualified and target_qualified in known_classes:
                        # Get the correct label for the source node
                        source_label = known_classes[current_class]  # Will be 'Class' or 'Interface'
                        print(f"    Creating IMPORT: {current_class} ({source_label}) -> {target_qualified} ({known_classes[target_qualified]})")
                        if self.create_import_relationship_with_label(current_class, source_label, target_qualified, known_classes[target_qualified]):
                            import_count += 1
                        else:
                            print(f"    Failed to create IMPORT relationship")

        print(f"  ✅ Created {import_count} import relationships")

        # Phase 2: Build inheritance relationships
        print("🧬 Phase 2: Analyzing inheritance relationships...")
        inheritance_count = 0
        for ts_file in typescript_files:
            print(f"  🔍 Analyzing inheritance in: {ts_file}")
            inheritance_relations = self.parse_typescript_file_inheritance(ts_file)
            print(f"    Found {len(inheritance_relations)} inheritance relations in file")
            
            for child_class, parent_name, relationship_type in inheritance_relations:
                print(f"    Processing: {child_class} {relationship_type} {parent_name}")
                
                # Resolve parent class name to qualified name
                parent_qualified = self.resolve_class_name_to_qualified(parent_name, known_classes)
                print(f"    Parent resolved to: {parent_qualified}")
                
                if parent_qualified and child_class in known_classes:
                    print(f"    ✅ Both classes exist - creating relationship")
                    # Store inheritance relationship
                    if child_class not in self.class_inherited:
                        self.class_inherited[child_class] = []
                    self.class_inherited[child_class].append(parent_qualified)
                    
                    # Create inheritance relationship
                    if self.create_inheritance_relationship(child_class, parent_qualified, relationship_type):
                        inheritance_count += 1
                        print(f"  🔗 {child_class} {relationship_type.lower()} {parent_qualified}")
                    else:
                        print(f"    ❌ Failed to create relationship")
                else:
                    print(f"    ❌ Missing classes - parent_qualified: {parent_qualified}, child in known: {child_class in known_classes}")
                    if not parent_qualified:
                        print(f"       Available classes: {list(known_classes.keys())}")

        print(f"  ✅ Created {inheritance_count} inheritance relationships")

        # Phase 3: Propagate inherited methods
        print("⚡ Phase 3: Propagating inherited methods...")
        total_propagations = 0
        for child_class in self.class_inherited.keys():
            for parent_class in self.class_inherited[child_class]:
                self.propagate_inherited_methods(child_class, parent_class)
                total_propagations += 1

        print(f"  ✅ Processed {total_propagations} inheritance relationships for method propagation")
        print(f"🎉 TypeScript deep analysis completed successfully!")