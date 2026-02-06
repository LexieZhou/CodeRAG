import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .ast_utils import method_decorator

# Import Tree-sitter components
try:
    from tree_sitter import Language, Parser, Node
    from tree_sitter_java import language as java_language_so
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False
    print("⚠️ Tree-sitter Java not available, falling back to basic parsing")


class JavaAstManager:
    """Java AST Manager for analyzing inheritance, imports, and method relationships based on existing Graph data."""

    def __init__(self, project_path: str, task_id: str, graph_interface):
        self.project_path = project_path
        self.root_path = project_path
        self.task_id = task_id
        self.class_inherited = {}  # {child_class: [parent_classes]}
        self.processed_relations = set()
        self.visited = []
        self.ingestor = graph_interface
        
        # Initialize Tree-sitter parser
        self.parser = None
        self.java_language = None
        if TREE_SITTER_AVAILABLE:
            try:
                self.java_language = Language(java_language_so())
                self.parser = Parser(self.java_language)
                print("✅ Tree-sitter Java parser initialized successfully")
            except Exception as e:
                print(f"⚠️ Failed to initialize Tree-sitter Java parser: {e}")
                self.parser = None

    def _execute_query(self, query, parameters=None):
        """Execute query using Neo4j driver."""
        with self.ingestor.driver.session() as session:
            return session.run(query, parameters or {}).data()

    def get_java_files(self, directory: str) -> List[str]:
        """Get all Java files in a directory recursively."""
        java_files = []
        for root, dirs, files in os.walk(directory):
            # Skip common build/target directories
            dirs[:] = [d for d in dirs if d not in {'target', 'build', '.git', 'node_modules', '.idea'}]
            for file in files:
                if file.endswith('.java'):
                    java_files.append(os.path.join(root, file))
        return java_files

    def get_existing_java_classes(self) -> Dict[str, str]:
        """Get all existing Java classes from Graph database."""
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
                # Determine if it's a Java class (heuristic: contains package-like qualified name)
                if qualified_name and '.' in qualified_name:
                    label = 'Interface' if 'Interface' in labels else 'Class'
                    classes[qualified_name] = label
        
        print(f"📊 Found {len(classes)} existing Java classes/interfaces in Graph")
        return classes

    def parse_java_file_imports(self, file_path: str) -> List[str]:
        """Parse import statements from Java file using Tree-sitter."""
        imports = []
        if not self.parser:
            print(f"⚠️ Tree-sitter not available, skipping imports for {file_path}")
            return imports
            
        try:
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            # Use manual AST traversal to find import declarations (more reliable than queries)
            for child in root_node.children:
                if child.type == "import_declaration":
                    # Extract the import path from this import_declaration
                    for grandchild in child.children:
                        if grandchild.type in ["scoped_identifier", "identifier"]:
                            import_path = grandchild.text.decode('utf-8')
                            imports.append(import_path)
                            break
                        elif grandchild.type == 'asterisk':
                            # Handle wildcard imports - get the package part
                            for sibling in child.children:
                                if sibling.type in ['scoped_identifier', 'identifier']:
                                    wildcard_import = sibling.text.decode('utf-8') + '.*'
                                    imports.append(wildcard_import)
                                    break
                            break
            
        except Exception as e:
            print(f"⚠️ Error parsing imports from {file_path}: {e}")
        return imports

    def parse_java_file_package(self, file_path: str) -> Optional[str]:
        """Parse package declaration from Java file using Tree-sitter."""
        if not self.parser:
            return None
            
        try:
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            # Use simpler approach: find package_declaration node and extract the package name
            for child in root_node.children:
                if child.type == "package_declaration":
                    # Find the scoped_identifier within package_declaration
                    for grandchild in child.children:
                        if grandchild.type in ["scoped_identifier", "identifier"]:
                            return grandchild.text.decode('utf-8')
                    break
                
        except Exception as e:
            print(f"⚠️ Error parsing package from {file_path}: {e}")
        return None

    def get_java_dotted_name(self, file_path: str) -> str:
        """Convert Java file path to dotted name, similar to ast_utils.get_dotted_name but for .java files."""
        # Remove the root path prefix
        rest = file_path[len(self.project_path):]
        # Remove leading path separator if present
        if rest.startswith(os.path.sep):
            rest = rest[1:]
        # Remove .java extension
        if rest.endswith('.java'):
            rest = rest[:-5]  # Remove '.java'
        # Split by path separator and filter empty strings
        split = [s for s in rest.split(os.path.sep) if s != '']
        return '.'.join(split)

    def get_class_qualified_name_from_file(self, file_path: str) -> Optional[str]:
        """Get the qualified class name for a Java file using same approach as Python AST manager."""
        class_name = Path(file_path).stem
        project_name = Path(self.project_path).name
        
        # Use Java-specific dotted name conversion
        module_dotted_name = self.get_java_dotted_name(file_path)
        
        if module_dotted_name:
            # Build qualified name: project.module.class
            full_qualified_name = f"{project_name}.{module_dotted_name}.{class_name}"
            return full_qualified_name
        else:
            # For files in project root
            return f"{project_name}.{class_name}.{class_name}"

    def parse_java_file_inheritance(self, file_path: str) -> List[Tuple[str, str, str]]:
        """Parse inheritance relationships from Java file using Tree-sitter. Returns [(child_class, parent_class, relationship_type)]."""
        inheritance_relations = []
        if not self.parser:
            print(f"⚠️ Tree-sitter not available, skipping inheritance for {file_path}")
            return inheritance_relations
            
        try:
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            # Get package info for qualified names (may be None for default package)
            package = self.parse_java_file_package(file_path)
            if package is None:
                print(f"📦 File {Path(file_path).name} is in default package (no package declaration)")
                # This is normal for simple Java files
            
            # Use manual tree traversal instead of complex queries to avoid syntax issues
            inheritance_relations.extend(self._extract_inheritance_relationships(root_node, file_path))
                        
        except Exception as e:
            print(f"⚠️ Error parsing inheritance from {file_path}: {e}")
        
        return inheritance_relations

    def _extract_inheritance_relationships(self, node: 'Node', file_path: str) -> List[Tuple[str, str, str]]:
        """Extract inheritance relationships by manually traversing the AST."""
        relationships = []
        
        def traverse_node(current_node):
            # Look for class declarations
            if current_node.type == "class_declaration":
                class_name = None
                extends_class = None
                implements_interfaces = []
                
                # Parse class declaration children
                for child in current_node.children:
                    if child.type == "identifier":
                        class_name = child.text.decode("utf-8")
                    elif child.type == "superclass":
                        # Find the type_identifier in superclass
                        for grandchild in child.children:
                            if grandchild.type == "type_identifier":
                                extends_class = grandchild.text.decode("utf-8")
                                break
                    elif child.type == "super_interfaces":
                        # Find interface type list in super_interfaces
                        for grandchild in child.children:
                            if grandchild.type == "type_list":
                                for interface_child in grandchild.children:
                                    if interface_child.type == "type_identifier":
                                        interface_name = interface_child.text.decode("utf-8")
                                        implements_interfaces.append(interface_name)
                                    elif interface_child.type == "generic_type":
                                        # Handle generic interfaces like List<String>
                                        for nested_child in interface_child.children:
                                            if nested_child.type == "type_identifier":
                                                interface_name = nested_child.text.decode("utf-8")
                                                implements_interfaces.append(interface_name)
                                                break
                
                if class_name:
                    # Use the same dotted name approach as get_class_qualified_name_from_file
                    project_name = Path(self.project_path).name
                    module_dotted_name = self.get_java_dotted_name(file_path)
                    
                    if module_dotted_name:
                        child_qualified = f"{project_name}.{module_dotted_name}.{class_name}"
                    else:
                        child_qualified = f"{project_name}.{class_name}.{class_name}"
                    
                    # Add extends relationship
                    if extends_class:
                        relationships.append((child_qualified, extends_class, "INHERITS"))
                    
                    # Add implements relationships
                    for interface_name in implements_interfaces:
                        relationships.append((child_qualified, interface_name, "IMPLEMENTS"))
            
            # Recursively traverse children
            for child in current_node.children:
                traverse_node(child)
        
        traverse_node(node)
        return relationships
    
    def extract_instantiations(self, node: 'Node', file_path: str) -> List[Dict[str, any]]:
        """Extract all object instantiations (new expressions) from Java AST."""
        instantiations = []
        
        def traverse_for_new(current_node, containing_method=None, containing_class=None):
            # Look for object creation expressions (new ClassName())
            if current_node.type == "object_creation_expression":
                class_name = None
                
                # Get the type being instantiated
                for child in current_node.children:
                    if child.type == "type_identifier":
                        class_name = child.text.decode('utf-8')
                        break
                    elif child.type == "generic_type":
                        # Handle generic types like new ArrayList<String>()
                        for grandchild in child.children:
                            if grandchild.type == "type_identifier":
                                class_name = grandchild.text.decode('utf-8')
                                break
                    elif child.type == "scoped_type_identifier":
                        # Handle qualified names like new com.example.MyClass()
                        class_name = child.text.decode('utf-8')
                
                if class_name:
                    instantiations.append({
                        'class_name': class_name,
                        'containing_method': containing_method,
                        'containing_class': containing_class,
                        'location': (current_node.start_point, current_node.end_point),
                        'file_path': file_path
                    })
            
            # Track current class and method context
            new_class = containing_class
            new_method = containing_method
            
            if current_node.type == "class_declaration":
                for child in current_node.children:
                    if child.type == "identifier":
                        new_class = child.text.decode('utf-8')
                        break
            elif current_node.type == "method_declaration":
                for child in current_node.children:
                    if child.type == "identifier":
                        new_method = child.text.decode('utf-8')
                        break
            
            # Recursively traverse
            for child in current_node.children:
                traverse_for_new(child, new_method, new_class)
        
        traverse_for_new(node)
        return instantiations
    
    def extract_uses_relationships(self, node: 'Node', file_path: str) -> List[Dict[str, any]]:
        """Extract type uses from field declarations, method parameters, return types, etc."""
        uses = []
        
        def traverse_for_uses(current_node, containing_class=None):
            # Field declarations
            if current_node.type == "field_declaration":
                type_name = None
                for child in current_node.children:
                    if child.type in ["type_identifier", "generic_type"]:
                        type_name = self._extract_type_name(child)
                        break
                
                if type_name and containing_class:
                    uses.append({
                        'source': containing_class,
                        'target_type': type_name,
                        'usage_type': 'field',
                        'file_path': file_path
                    })
            
            # Method parameters
            elif current_node.type == "formal_parameter":
                type_name = None
                for child in current_node.children:
                    if child.type in ["type_identifier", "generic_type", "array_type"]:
                        type_name = self._extract_type_name(child)
                        break
                
                if type_name and containing_class:
                    uses.append({
                        'source': containing_class,
                        'target_type': type_name,
                        'usage_type': 'parameter',
                        'file_path': file_path
                    })
            
            # Method return types
            elif current_node.type == "method_declaration":
                return_type = None
                method_name = None
                
                for child in current_node.children:
                    if child.type in ["type_identifier", "generic_type", "array_type", "void_type"]:
                        if child.type != "void_type":
                            return_type = self._extract_type_name(child)
                    elif child.type == "identifier":
                        method_name = child.text.decode('utf-8')
                
                if return_type and containing_class:
                    uses.append({
                        'source': containing_class,
                        'target_type': return_type,
                        'usage_type': 'return_type',
                        'file_path': file_path
                    })
            
            # Local variable declarations
            elif current_node.type == "local_variable_declaration":
                type_name = None
                for child in current_node.children:
                    if child.type in ["type_identifier", "generic_type", "array_type"]:
                        type_name = self._extract_type_name(child)
                        break
                
                if type_name and containing_class:
                    uses.append({
                        'source': containing_class,
                        'target_type': type_name,
                        'usage_type': 'local_variable',
                        'file_path': file_path
                    })
            
            # instanceof checks
            elif current_node.type == "instanceof_expression":
                type_name = None
                for child in current_node.children:
                    if child.type == "type_identifier":
                        type_name = child.text.decode('utf-8')
                        break
                
                if type_name and containing_class:
                    uses.append({
                        'source': containing_class,
                        'target_type': type_name,
                        'usage_type': 'instanceof',
                        'file_path': file_path
                    })
            
            # Track current class context
            new_class = containing_class
            if current_node.type == "class_declaration":
                for child in current_node.children:
                    if child.type == "identifier":
                        new_class = child.text.decode('utf-8')
                        break
            
            # Recursively traverse
            for child in current_node.children:
                traverse_for_uses(child, new_class)
        
        traverse_for_uses(node)
        return uses
    
    def _extract_type_name(self, type_node: 'Node') -> Optional[str]:
        """Helper to extract type name from various type nodes."""
        if type_node.type == "type_identifier":
            return type_node.text.decode('utf-8')
        elif type_node.type == "generic_type":
            # Get the base type (e.g., List from List<String>)
            for child in type_node.children:
                if child.type == "type_identifier":
                    return child.text.decode('utf-8')
        elif type_node.type == "array_type":
            # Get the element type (e.g., String from String[])
            for child in type_node.children:
                if child.type == "type_identifier":
                    return child.text.decode('utf-8')
        elif type_node.type == "scoped_type_identifier":
            # Qualified type like com.example.MyClass
            return type_node.text.decode('utf-8')
        return None

    def map_java_import_to_qualified_name(self, java_import: str, known_classes: Dict[str, str]) -> Optional[str]:
        """Map a Java import (like com.animalshelter.models.Animal) to codebase_rag qualified name."""
        # For Java imports like "com.animalshelter.models.Animal":
        # - Extract package: "com.animalshelter.models" 
        # - Extract class: "Animal"
        if '.' not in java_import:
            # Simple class name import
            class_name = java_import
            package_parts = []
        else:
            parts = java_import.split('.')
            class_name = parts[-1]
            package_parts = parts[:-1]
        
        # Find matching qualified names in the graph that end with the expected pattern
        # For com.animalshelter.models.Animal, look for names ending with: 
        # ...com.animalshelter.models.Animal.Animal
        
        candidates = []
        for qname in known_classes.keys():
            qname_parts = qname.split('.')
            # Check if this qualified name could match the import
            if len(qname_parts) >= 2 and qname_parts[-1] == class_name:
                # Check if the package path appears in the qualified name
                if package_parts:
                    package_path = '.'.join(package_parts)
                    if package_path in qname:
                        candidates.append(qname)
                else:
                    # No package, just match by class name
                    candidates.append(qname)
        
        if len(candidates) == 1:
            return candidates[0]
        elif len(candidates) > 1:
            # Multiple candidates - use first one (could be improved with better heuristics)
            return candidates[0]
        else:
            # No mapping found (likely external library import like java.util.*)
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
        try:
            # For IMPLEMENTS, try Interface first, then fallback to Class if not found
            if relationship_type == "IMPLEMENTS":
                # First try with Interface label
                try:
                    self.ingestor.ensure_relationship_batch(
                        ("Class", "qualified_name", child_class),
                        relationship_type,
                        ("Interface", "qualified_name", parent_class),
                    )
                    return True
                except Exception:
                    # Fallback to Class label (in case interface was mislabeled)
                    print(f"⚠️ Interface {parent_class} not found, trying as Class")
                    self.ingestor.ensure_relationship_batch(
                        ("Class", "qualified_name", child_class),
                        relationship_type,
                        ("Class", "qualified_name", parent_class),
                    )
                    return True
            else:
                # For INHERITS, always use Class
                self.ingestor.ensure_relationship_batch(
                    ("Class", "qualified_name", child_class),
                    relationship_type,
                    ("Class", "qualified_name", parent_class),
                )
                return True
        except Exception as e:
            print(f"⚠️ Error creating {relationship_type} relationship: {e}")
            return False
    
    def create_instantiates_relationship(self, source_method: str, target_class: str):
        """Create INSTANTIATES relationship for object creation."""
        try:
            self.ingestor.ensure_relationship_batch(
                ("Method", "qualified_name", source_method),
                "INSTANTIATES",
                ("Class", "qualified_name", target_class),
            )
            return True
        except Exception as e:
            print(f"⚠️ Error creating instantiates relationship: {e}")
            return False
    
    def create_uses_relationship(self, source_class: str, target_class: str, usage_type: str):
        """Create USES relationship for type dependencies."""
        try:
            self.ingestor.ensure_relationship_batch(
                ("Class", "qualified_name", source_class),
                "USES",
                ("Class", "qualified_name", target_class),
                properties={'usage_type': usage_type}
            )
            return True
        except Exception as e:
            print(f"⚠️ Error creating uses relationship: {e}")
            return False
    
    def create_overrides_relationship(self, child_method: str, parent_method: str):
        """Create OVERRIDES relationship between methods."""
        try:
            self.ingestor.ensure_relationship_batch(
                ("Method", "qualified_name", child_method),
                "OVERRIDES",
                ("Method", "qualified_name", parent_method),
            )
            return True
        except Exception as e:
            print(f"⚠️ Error creating overrides relationship: {e}")
            return False

    def propagate_inherited_methods(self, child_class: str, parent_class: str):
        """Propagate methods from parent class to child class and detect overrides."""
        relation_key = (child_class, parent_class)
        if relation_key in self.processed_relations:
            return
        self.processed_relations.add(relation_key)

        parent_methods = self.get_all_methods_of_class(parent_class)
        if not parent_methods:
            return
        
        methods_propagated = 0
        methods_overridden = 0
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
            else:
                # Method is overridden - create OVERRIDES relationship
                for child_method in existing_methods:
                    if self.create_overrides_relationship(child_method, method_qualified_name):
                        methods_overridden += 1

        # Recursively process grandparent classes
        if parent_class in self.class_inherited:
            grandparents = self.class_inherited[parent_class]
            for grandparent_class in grandparents:
                self.propagate_inherited_methods(child_class, grandparent_class)

    def run(self, java_files: Optional[List[str]] = None):
        """Run Java deep analysis."""
        self._run(java_files)

    @method_decorator
    def _run(self, java_files: Optional[List[str]] = None):
        """Main execution method for Java deep analysis."""
        if java_files is None:
            java_files = self.get_java_files(self.project_path)

        print(f"🔍 Starting Java deep analysis for {len(java_files)} files...")

        # Get existing classes from Graph database
        known_classes = self.get_existing_java_classes()
        if not known_classes:
            print("⚠️ No existing Java classes found in Graph. Skipping Java deep analysis.")
            return

        # Phase 1: Build import relationships
        print("📦 Phase 1: Analyzing import relationships...")
        import_count = 0
        for java_file in java_files:
            if java_file in self.visited:
                continue
            self.visited.append(java_file)

            current_class = self.get_class_qualified_name_from_file(java_file)
            if not current_class or current_class not in known_classes:
                continue

            imports = self.parse_java_file_imports(java_file)
            for import_stmt in imports:
                
                if import_stmt.endswith('.*'):
                    # Handle wildcard imports - find all classes in package
                    package_name = import_stmt[:-2]
                    # For wildcard imports, find all classes that contain this package path
                    package_classes = []
                    for qname in known_classes.keys():
                        if package_name in qname:
                            package_classes.append(qname)
                    
                    for target_class in package_classes:
                        if self.create_import_relationship(current_class, target_class, known_classes[target_class]):
                            import_count += 1
                else:
                    # Direct import - map Java import to codebase_rag qualified name
                    target_qualified = self.map_java_import_to_qualified_name(import_stmt, known_classes)
                    if target_qualified and target_qualified in known_classes:
                        if self.create_import_relationship(current_class, target_qualified, known_classes[target_qualified]):
                            import_count += 1

        print(f"  ✅ Created {import_count} import relationships")

        # Phase 2: Build inheritance relationships
        print("🧬 Phase 2: Analyzing inheritance relationships...")
        inheritance_count = 0
        for java_file in java_files:
            inheritance_relations = self.parse_java_file_inheritance(java_file)
            
            for child_class, parent_name, relationship_type in inheritance_relations:
                # Resolve parent class name to qualified name
                parent_qualified = self.resolve_class_name_to_qualified(parent_name, known_classes)
                
                if parent_qualified and child_class in known_classes:
                    # Store inheritance relationship
                    if child_class not in self.class_inherited:
                        self.class_inherited[child_class] = []
                    self.class_inherited[child_class].append(parent_qualified)
                    
                    # Create inheritance relationship
                    if self.create_inheritance_relationship(child_class, parent_qualified, relationship_type):
                        inheritance_count += 1

        print(f"  ✅ Created {inheritance_count} inheritance relationships")

        # Phase 3: Propagate inherited methods
        print("⚡ Phase 3: Propagating inherited methods...")
        total_propagations = 0
        for child_class in self.class_inherited.keys():
            for parent_class in self.class_inherited[child_class]:
                self.propagate_inherited_methods(child_class, parent_class)
                total_propagations += 1

        print(f"  ✅ Processed {total_propagations} inheritance relationships for method propagation")
        
        # Phase 4: Extract and create new relationships (INSTANTIATES, USES)
        print("🆕 Phase 4: Extracting advanced relationships...")
        instantiation_count = 0
        uses_count = 0
        
        for java_file in java_files:
            if not self.parser:
                break
                
            try:
                source_bytes = Path(java_file).read_bytes()
                tree = self.parser.parse(source_bytes)
                root_node = tree.root_node
                
                project_name = Path(self.project_path).name
                module_dotted_name = self.get_java_dotted_name(java_file)
                
                # Extract instantiations
                instantiations = self.extract_instantiations(root_node, java_file)
                for inst in instantiations:
                    if inst['containing_method'] and inst['containing_class'] and module_dotted_name:
                        # Build qualified method name
                        method_qualified = f"{project_name}.{module_dotted_name}.{inst['containing_class']}.{inst['containing_method']}"
                        # Resolve target class
                        target_class = self.resolve_class_name_to_qualified(inst['class_name'], known_classes)
                        if target_class:
                            if self.create_instantiates_relationship(method_qualified, target_class):
                                instantiation_count += 1
                
                # Extract uses relationships
                uses_relations = self.extract_uses_relationships(root_node, java_file)
                for use in uses_relations:
                    if use['source'] and module_dotted_name:
                        # Build qualified class name
                        source_qualified = f"{project_name}.{module_dotted_name}.{use['source']}"
                        # Resolve target type
                        target_type = self.resolve_class_name_to_qualified(use['target_type'], known_classes)
                        if target_type and source_qualified in known_classes:
                            if self.create_uses_relationship(source_qualified, target_type, use['usage_type']):
                                uses_count += 1
                
            except Exception as e:
                print(f"⚠️ Error processing {java_file} for advanced relationships: {e}")
                continue
        
        print(f"  ✅ Created {instantiation_count} INSTANTIATES relationships")
        print(f"  ✅ Created {uses_count} USES relationships")
        
        print(f"🎉 Java deep analysis completed successfully!")