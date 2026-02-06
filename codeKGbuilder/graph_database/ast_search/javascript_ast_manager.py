import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .ast_utils import method_decorator

# Import Tree-sitter components
try:
    from tree_sitter import Language, Parser, Node
    from tree_sitter_javascript import language as javascript_language_so
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False
    print("⚠️ Tree-sitter JavaScript not available, falling back to basic parsing")


class JavaScriptAstManager:
    """JavaScript AST Manager for analyzing inheritance, imports, and method relationships based on existing Graph data."""

    def __init__(self, project_path: str, task_id: str, graph_interface):
        self.project_path = project_path
        self.root_path = project_path
        self.task_id = task_id
        self.class_inherited = {}  # {child_class: [parent_classes]}
        self.processed_relations = set()
        self.visited = []
        self.ingestor = graph_interface

        self.parser = None
        self.javascript_language = None
        if TREE_SITTER_AVAILABLE:
            try:
                self.javascript_language = Language(javascript_language_so())
                self.parser = Parser(self.javascript_language)
                print("✅ Tree-sitter JavaScript parser initialized successfully")
            except Exception as e:
                print(f"⚠️ Failed to initialize Tree-sitter JavaScript parser: {e}")
                self.parser = None

    def _execute_query(self, query, parameters=None):
        """Execute query using Neo4j driver."""
        return self.ingestor.driver.session().run(query, parameters or {}).data()

    def get_javascript_files(self, directory: str) -> List[str]:
        """Get all JavaScript files in a directory recursively."""
        js_files = []
        for root, dirs, files in os.walk(directory):
            # Skip common build/target directories
            dirs[:] = [d for d in dirs if d not in {'node_modules', 'dist', 'build', '.git', '.next', 'coverage'}]
            for file in files:
                if file.endswith(('.js', '.jsx', '.mjs', '.cjs')):
                    js_files.append(os.path.join(root, file))
        return js_files

    def get_existing_javascript_classes(self) -> Dict[str, str]:
        """Get all existing JavaScript classes from Graph database."""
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
                    # In JavaScript, functions can act as classes, so include both
                    label = 'Function' if 'Function' in labels else 'Class'
                    classes[qualified_name] = label
        
        print(f"📊 Found {len(classes)} existing JavaScript classes/functions in Graph")
        return classes

    def parse_javascript_file_imports(self, file_path: str) -> List[Dict[str, any]]:
        """Parse import statements from JavaScript file using Tree-sitter."""
        imports = []
        if not self.parser:
            return imports
            
        try:
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            # Find different types of import patterns
            for child in root_node.children:
                if child.type == "import_statement":
                    # ES6 imports: import ... from '...'
                    import_info = self._parse_es6_import_statement(child)
                    if import_info:
                        imports.extend(import_info)
                elif child.type in ["variable_declaration", "lexical_declaration"]:
                    # CommonJS require: const/var/let ... = require('...')
                    require_info = self._parse_commonjs_require(child)
                    if require_info:
                        imports.extend(require_info)
                elif child.type == "expression_statement":
                    # Dynamic imports or require calls
                    dynamic_info = self._parse_dynamic_imports(child)
                    if dynamic_info:
                        imports.extend(dynamic_info)
            
        except Exception as e:
            print(f"⚠️ Error parsing imports from {file_path}: {e}")
        return imports

    def _parse_es6_import_statement(self, import_node: 'Node') -> List[Dict[str, any]]:
        """Parse ES6 import statement."""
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
                imports.extend(self._parse_named_imports(child))
        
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
                    imports.append({
                        'type': 'named',
                        'name': name,
                        'alias': alias
                    })
        
        return imports

    def _parse_commonjs_require(self, var_decl: 'Node') -> List[Dict[str, any]]:
        """Parse CommonJS require statements."""
        imports = []
        
        for child in var_decl.children:
            if child.type == "variable_declarator":
                var_name = None
                destructured_names = []
                require_path = None
                
                for grandchild in child.children:
                    if grandchild.type == "identifier":
                        # Simple require: const Animal = require('./Animal')
                        var_name = grandchild.text.decode('utf-8')
                    elif grandchild.type == "object_pattern":
                        # Destructuring require: const { Dog, Cat } = require('./models')
                        destructured_names = self._parse_destructuring_pattern(grandchild)
                    elif grandchild.type == "call_expression":
                        # Check if it's a require() call
                        func_name = None
                        
                        for call_child in grandchild.children:
                            if call_child.type == "identifier":
                                func_name = call_child.text.decode('utf-8')
                            elif call_child.type == "arguments":
                                # Get the require path - try multiple node types
                                for arg_child in call_child.children:
                                    if arg_child.type in ["string", "string_literal"]:
                                        require_path = arg_child.text.decode('utf-8').strip('"\'')
                                        break
                        
                        if func_name == "require" and require_path:
                            if var_name:
                                # Simple require
                                imports.append({
                                    'type': 'require',
                                    'name': var_name,
                                    'source': require_path
                                })
                            elif destructured_names:
                                # Destructuring require
                                for name_info in destructured_names:
                                    imports.append({
                                        'type': 'require_destructured',
                                        'name': name_info['name'],
                                        'alias': name_info.get('alias'),
                                        'source': require_path
                                    })
        
        return imports
    
    def _parse_destructuring_pattern(self, pattern_node: 'Node') -> List[Dict[str, any]]:
        """Parse destructuring pattern for require statements."""
        names = []
        
        for child in pattern_node.children:
            if child.type == "shorthand_property_identifier_pattern":
                # Simple: { Dog, Cat }
                name = child.text.decode('utf-8')
                names.append({'name': name})
            elif child.type == "pair_pattern":
                # With alias: { Dog: DogClass, Cat: CatClass }
                original_name = None
                alias_name = None
                for grandchild in child.children:
                    if grandchild.type == "property_identifier":
                        original_name = grandchild.text.decode('utf-8')
                    elif grandchild.type == "identifier":
                        alias_name = grandchild.text.decode('utf-8')
                
                if original_name:
                    names.append({
                        'name': original_name,
                        'alias': alias_name
                    })
        
        return names

    def _parse_dynamic_imports(self, expr_stmt: 'Node') -> List[Dict[str, any]]:
        """Parse dynamic imports and other import patterns."""
        imports = []
        # This can be extended to handle dynamic import() calls
        # For now, keeping it simple
        return imports

    def get_javascript_dotted_name(self, file_path: str) -> str:
        """Convert JavaScript file path to dotted name."""
        # Remove the root path prefix
        rest = file_path[len(self.project_path):]
        # Remove leading path separator if present
        if rest.startswith(os.path.sep):
            rest = rest[1:]
        # Remove .js/.jsx/.mjs/.cjs extension
        if rest.endswith(('.js', '.jsx', '.mjs', '.cjs')):
            rest = rest.rsplit('.', 1)[0]
        # Split by path separator and filter empty strings
        split = [s for s in rest.split(os.path.sep) if s != '']
        return '.'.join(split)

    def parse_javascript_file_inheritance(self, file_path: str) -> List[Tuple[str, str, str]]:
        """Parse inheritance relationships from JavaScript file using Tree-sitter."""
        inheritance_relations = []
        if not self.parser:
            return inheritance_relations
            
        try:
            source_bytes = Path(file_path).read_bytes()
            tree = self.parser.parse(source_bytes)
            root_node = tree.root_node
            
            # Extract inheritance relationships
            inheritance_relations.extend(self._extract_javascript_inheritance(root_node, file_path))
                        
        except Exception as e:
            print(f"⚠️ Error parsing inheritance from {file_path}: {e}")
        
        return inheritance_relations

    def _extract_javascript_inheritance(self, node: 'Node', file_path: str) -> List[Tuple[str, str, str]]:
        """Extract inheritance relationships by manually traversing the AST."""
        relationships = []
        
        def traverse_node(current_node):
            # Look for ES6 class declarations
            if current_node.type == "class_declaration":
                class_name = None
                extends_class = None
                
                # Parse class declaration children
                for child in current_node.children:
                    if child.type == "identifier":
                        class_name = child.text.decode("utf-8")
                    elif child.type == "class_heritage":
                        # Parse extends clause - JavaScript structure is different from TypeScript
                        for heritage_child in child.children:
                            if heritage_child.type == "extends_clause":
                                for extends_child in heritage_child.children:
                                    if extends_child.type in ["identifier", "type_identifier"]:
                                        extends_class = extends_child.text.decode("utf-8")
                                        break
                            elif heritage_child.type in ["identifier", "type_identifier"]:
                                # JavaScript: class_heritage directly contains the parent class identifier
                                extends_class = heritage_child.text.decode("utf-8")
                                break
                
                if class_name:
                    # Build qualified name
                    project_name = Path(self.project_path).name
                    module_dotted_name = self.get_javascript_dotted_name(file_path)
                    
                    if module_dotted_name:
                        child_qualified = f"{project_name}.{module_dotted_name}.{class_name}"
                    else:
                        child_qualified = f"{project_name}.{class_name}"
                    
                    # Add extends relationship
                    if extends_class:
                        relationships.append((child_qualified, extends_class, "INHERITS"))
                        print(f"  🔗 Found inheritance: {class_name} extends {extends_class}")
            
            # Look for prototype-based inheritance patterns
            elif current_node.type == "assignment_expression":
                # Handle patterns like: Child.prototype = Object.create(Parent.prototype)
                inheritance_info = self._parse_prototype_inheritance(current_node)
                if inheritance_info:
                    relationships.append(inheritance_info)
            
            # Look for function constructors (traditional JS inheritance)
            elif current_node.type == "function_declaration":
                # This could be a constructor function
                # For now, we'll focus on explicit prototype assignments
                pass
            
            # Recursively traverse children
            for child in current_node.children:
                traverse_node(child)
        
        traverse_node(node)
        return relationships

    def _parse_prototype_inheritance(self, assignment_node: 'Node') -> Optional[Tuple[str, str, str]]:
        """Parse prototype-based inheritance patterns."""
        # Look for patterns like: Child.prototype = Object.create(Parent.prototype)
        # This is a simplified version - could be expanded for more patterns
        
        left_side = None
        right_side = None
        
        for child in assignment_node.children:
            if child.type == "member_expression" and left_side is None:
                # Left side: Child.prototype
                left_side = child.text.decode('utf-8')
            elif child.type == "call_expression":
                # Right side: Object.create(Parent.prototype)
                right_side = child.text.decode('utf-8')
        
        if left_side and right_side:
            # Extract class names from prototype assignments
            if '.prototype' in left_side and 'Object.create' in right_side:
                child_class = left_side.split('.prototype')[0]
                # Simple extraction - could be improved
                if '.prototype' in right_side:
                    parent_class = right_side.split('.prototype')[0].split('(')[-1]
                    
                    # Build qualified names
                    project_name = Path(self.project_path).name
                    child_qualified = f"{project_name}.{child_class}"
                    
                    print(f"  🔗 Found prototype inheritance: {child_class} inherits from {parent_class}")
                    return (child_qualified, parent_class, "INHERITS")
        
        return None

    def map_javascript_import_to_qualified_name(self, import_info: Dict[str, any], known_classes: Dict[str, str], current_file: str = None) -> Optional[str]:
        """Map a JavaScript import to codebase qualified name."""
        import_name = import_info['name']
        source_path = import_info['source']
        
        # Handle relative imports first
        if source_path.startswith('./') or source_path.startswith('../'):
            if current_file:
                # Convert relative path to absolute path using pathlib
                current_file_path = Path(current_file)
                
                # Try different JavaScript file extensions
                for ext in ['.js', '.jsx', '.mjs', '.cjs']:
                    target_file_path = (current_file_path.parent / (source_path + ext)).resolve()
                    
                    # Convert absolute path to qualified name
                    target_qualified_name = self.get_javascript_dotted_name(str(target_file_path))
                    
                    if target_qualified_name:
                        # Build the full qualified class name
                        project_name = Path(self.project_path).name
                        full_qualified_name = f"{project_name}.{target_qualified_name}.{import_name}"
                        
                        # Check if this qualified name exists
                        if full_qualified_name in known_classes:
                            return full_qualified_name
                
                # Also try without extension (for index files or modules)
                target_file_path = (current_file_path.parent / source_path).resolve()
                target_qualified_name = self.get_javascript_dotted_name(str(target_file_path))
                
                if target_qualified_name:
                    project_name = Path(self.project_path).name
                    full_qualified_name = f"{project_name}.{target_qualified_name}.{import_name}"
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
        """Create INHERITS relationship."""
        try:
            # For JavaScript, both child and parent are likely Class or Function
            self.ingestor.ensure_relationship_batch(
                ("Class", "qualified_name", child_class),
                relationship_type,
                ("Class", "qualified_name", parent_class),
            )
            return True
        except Exception as e:
            print(f"⚠️ Error creating {relationship_type} relationship: {e}")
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

    def run(self, javascript_files: Optional[List[str]] = None):
        """Run JavaScript deep analysis."""
        self._run(javascript_files)

    @method_decorator
    def _run(self, javascript_files: Optional[List[str]] = None):
        """Main execution method for JavaScript deep analysis."""
        if javascript_files is None:
            javascript_files = self.get_javascript_files(self.project_path)

        print(f"🔍 Starting JavaScript deep analysis for {len(javascript_files)} files...")

        # Get existing classes from Graph database
        known_classes = self.get_existing_javascript_classes()
        if not known_classes:
            print("⚠️ No existing JavaScript classes found in Graph. Skipping JavaScript deep analysis.")
            return

        # Phase 1: Build import relationships
        print("📦 Phase 1: Analyzing import relationships...")
        import_count = 0
        for js_file in javascript_files:
            if js_file in self.visited:
                continue
            self.visited.append(js_file)

            # Get current class/function from the file
            project_name = Path(self.project_path).name
            module_dotted_name = self.get_javascript_dotted_name(js_file)
            
            # Find matching classes for this file
            file_classes = []
            for qname in known_classes.keys():
                if module_dotted_name and module_dotted_name in qname:
                    file_classes.append(qname)
            
            if not file_classes:
                continue

            imports = self.parse_javascript_file_imports(js_file)
            for current_class in file_classes:
                for import_info in imports:
                    target_qualified = self.map_javascript_import_to_qualified_name(import_info, known_classes, js_file)
                    if target_qualified and target_qualified in known_classes:
                        if self.create_import_relationship(current_class, target_qualified, known_classes[target_qualified]):
                            import_count += 1

        print(f"  ✅ Created {import_count} import relationships")

        # Phase 2: Build inheritance relationships
        print("🧬 Phase 2: Analyzing inheritance relationships...")
        inheritance_count = 0
        for js_file in javascript_files:
            inheritance_relations = self.parse_javascript_file_inheritance(js_file)
            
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
                        print(f"  🔗 {child_class} {relationship_type.lower()} {parent_qualified}")

        print(f"  ✅ Created {inheritance_count} inheritance relationships")

        # Phase 3: Propagate inherited methods
        print("⚡ Phase 3: Propagating inherited methods...")
        total_propagations = 0
        for child_class in self.class_inherited.keys():
            for parent_class in self.class_inherited[child_class]:
                self.propagate_inherited_methods(child_class, parent_class)
                total_propagations += 1

        print(f"  ✅ Processed {total_propagations} inheritance relationships for method propagation")
        print(f"🎉 JavaScript deep analysis completed successfully!")