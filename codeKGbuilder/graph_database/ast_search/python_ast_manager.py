import ast
import os
import pathlib
from collections import defaultdict

# GraphDatabaseHandler import removed - only using Neo4jIngestor now

from .ast_utils import (get_dotted_name, get_module_name, get_py_files,
                        method_decorator, module_name_to_path)


class AstManager:

    def __init__(self, project_path: str, task_id: str, graph_interface):
        self.project_path = project_path
        self.root_path = project_path
        self.task_id = task_id
        # self._build_index()
        self.class_inherited = {}
        self.processed_relations = set()  # 用于记录已经处理过的关系
        self.visited = []
        self.ingestor = graph_interface

    def _execute_query(self, query, parameters=None):
        """Execute query using Neo4j driver."""
        with self.ingestor.driver.session() as session:
            return session.run(query, parameters or {}).data()

    def get_qualified_name_from_graph(self, module_full_name, target_name):
        query = (
            f"MATCH (m:Module {{qualified_name: '{module_full_name}'}})"
            f'-[:DEFINES|DEFINES_METHOD]->(c '
            f"{{name: '{target_name}'}}) "
            'RETURN c.qualified_name as qualified_name, labels(c) AS labels')
        response = self._execute_query(query)
        if response:
            qualified_name, labels = response[0]['qualified_name'], response[0]['labels']
            label = next(lbl for lbl in labels if lbl in [
                'Module', 'Class', 'Function', 'Method',
            ])
            return qualified_name, label
        else:
            return None, None

    def resolve_base_class_name(self, class_name):
        """
        Resolve base class name globally across the project.
        Assumes class names are unique within the project.
        """
        # Search globally for any class with this name
        query = (
            f"MATCH (c:Class {{name: '{class_name}'}}) "
            'RETURN c.qualified_name as qualified_name, labels(c) AS labels '
            'LIMIT 1')
        
        response = self._execute_query(query)
        if response:
            qualified_name, labels = response[0]['qualified_name'], response[0]['labels']
            label = next(lbl for lbl in labels if lbl in [
                'Module', 'Class', 'Function', 'Method', 'GLOBAL_VARIABLE',
                'FIELD'
            ])
            return qualified_name, label
        else:
            return None, None

    def get_all_name_from_graph(self, module_full_name):
        query = f"""
MATCH (m:Module {{qualified_name: '{module_full_name}'}})-[:DEFINES|DEFINES_METHOD]->(c)
RETURN c.qualified_name as qualified_name, labels(c) AS labels
"""

        def get_type_label(labels):
            type_label = next(lbl for lbl in labels if lbl in [
                'Module', 'Class', 'Function', 'Method'
            ])
            return type_label

        response = self._execute_query(query)

        if response:
            return [[record['qualified_name'],
                     get_type_label(record['labels'])] for record in response]
        else:
            return None

    def get_all_edge_of_class(self, class_full_name):
        query = f"""
MATCH (c:Class {{qualified_name: '{class_full_name}'}})-[r:DEFINES_METHOD|HAS_FIELD]->(m)
RETURN m.qualified_name as qualified_name, m.name as name, type(r) as relationship_type
"""
        response = self._execute_query(query)
        if response:
            methods = [(record['qualified_name'], record['name'],
                        record['relationship_type']) for record in response]
            return methods
        else:
            return None

    def check_exist_edge_of_class(self, class_full_name, node_name):
        query = (
            f"MATCH (c:Class {{qualified_name: '{class_full_name}'}}) "
            f"-[r:DEFINES_METHOD|HAS_FIELD]->(m {{name: '{node_name}'}}) "
            'RETURN m.qualified_name as qualified_name')
        response = self._execute_query(query)
        if response:
            methods = [record['qualified_name'] for record in response]
            return methods
        else:
            return None

    def run(self, py_files=None):
        self._run(py_files)

    @method_decorator
    def _run(self, py_files=None):
        if py_files is None:
            py_files = get_py_files(self.project_path)

        # Phase 1: Build import relationships
        for py_file in py_files:
            self.build_modules_contain(py_file)

        # Phase 2: Build inheritance relationships
        for py_file in py_files:
            self.build_inherited(py_file)

        # Phase 3: Propagate methods through inheritance
        method_propagation_count = 0
        for cur_class_full_name in self.class_inherited.keys():
            for base_class_full_name in self.class_inherited[
                    cur_class_full_name]:
                method_propagation_count += 1
                self._build_inherited_method(cur_class_full_name,
                                             base_class_full_name)

    def _build_inherited_method(self, cur_class_full_name,
                                base_class_full_name):
        # 创建一个关系的唯一标识符
        relation_key = (cur_class_full_name, base_class_full_name)
        # 如果这个关系已经处理过，直接返回
        if relation_key in self.processed_relations:
            return
        # 将当前关系标记为已处理
        self.processed_relations.add(relation_key)

        methods = self.get_all_edge_of_class(base_class_full_name)
        if methods is None:
            return
        
        for node_full_name, name, type in methods:
            # 可能有overwrite的情况
            existing_methods = self.check_exist_edge_of_class(cur_class_full_name, name)
            
            if not existing_methods:
                # Use Neo4jIngestor interface for method inheritance
                try:
                    self.ingestor.ensure_relationship_batch(
                        ("Class", "qualified_name", cur_class_full_name),
                        type,  # DEFINES_METHOD or HAS_FIELD
                        ("Method" if type == "DEFINES_METHOD" else "Field", "qualified_name", node_full_name),
                    )
                except Exception:
                    pass

        # Recursively process grandparent classes
        if base_class_full_name in self.class_inherited.keys():
            grandparents = self.class_inherited[base_class_full_name]
            for base_base_class_full_name in grandparents:
                self._build_inherited_method(cur_class_full_name,
                                             base_base_class_full_name)

    def _build_modules_contain_edge(self, target_module_full_name, target_name,
                                    cur_module_full_name):
        target_full_name, target_label = self.get_qualified_name_from_graph(
            target_module_full_name, target_name)
        if not target_full_name:
            return False

        # Use Neo4jIngestor interface
        try:
            self.ingestor.ensure_relationship_batch(
                ("Module", "qualified_name", cur_module_full_name),
                "IMPORT",
                (target_label, "qualified_name", target_full_name),
                properties={'association_type': target_label}
            )
            return True
        except Exception:
            return False

    def _build_modules_contain_edge_all(self, target_module_full_name,
                                        cur_module_full_name):
        target_list = self.get_all_name_from_graph(target_module_full_name)

        if not target_list:
            return False

        for target_full_name, target_label in target_list:
            # Use Neo4jIngestor interface
            try:
                self.ingestor.ensure_relationship_batch(
                    ("Module", "qualified_name", cur_module_full_name),
                    "IMPORT",
                    (target_label, "qualified_name", target_full_name),
                    properties={'association_type': target_label}
                )
            except Exception:
                return False

        return True

    def build_modules_contain(self, file_full_path):
        if file_full_path in self.visited:
            return None
        self.visited.append(file_full_path)

        try:
            file_content = pathlib.Path(file_full_path).read_text()
            tree = ast.parse(file_content)
        except Exception:
            # failed to read/parse one file, we should ignore it
            return None

        # Use parent directory of root_path to match static analysis qualified names
        static_analysis_root = os.path.dirname(self.root_path)
        
        if '__init__.py' in file_full_path:
            cur_module_full_name = get_dotted_name(
                static_analysis_root, os.path.dirname(file_full_path))
        else:
            cur_module_full_name = get_dotted_name(static_analysis_root,
                                                   file_full_path)

        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target_module_full_name = get_module_name(file_full_path, node,
                                                      static_analysis_root)
            if not target_module_full_name:
                continue
            # Check if the target module actually exists in our project
            module_exists_query = f"MATCH (m:Module {{qualified_name: '{target_module_full_name}'}}) RETURN m LIMIT 1"
            module_exists = self._execute_query(module_exists_query)
            
            if not module_exists:
                continue

            for target in node.names:
                target_name = target.name

                if target_name == '*':
                    if not self._build_modules_contain_edge_all(
                            target_module_full_name, cur_module_full_name):
                        module_path = module_name_to_path(
                            target_module_full_name, self.root_path)
                        file_path = os.path.join(self.root_path, module_path,
                                                 '__init__.py')
                        if os.path.exists(file_path):
                            self.build_modules_contain(file_path)
                    self._build_modules_contain_edge_all(
                        target_module_full_name, cur_module_full_name)
                else:
                    if not self._build_modules_contain_edge(
                            target_module_full_name, target_name,
                            cur_module_full_name):
                        module_path = module_name_to_path(
                            target_module_full_name, self.root_path)
                        file_path = os.path.join(self.root_path, module_path,
                                                 '__init__.py')
                        if os.path.exists(file_path):
                            self.build_modules_contain(file_path)
                    self._build_modules_contain_edge(target_module_full_name,
                                                     target_name,
                                                     cur_module_full_name)

    def build_inherited(self, file_full_path):
        try:
            file_content = pathlib.Path(file_full_path).read_text()
            tree = ast.parse(file_content)
        except Exception:
            return None

        # Use parent directory of root_path to match static analysis qualified names
        static_analysis_root = os.path.dirname(self.root_path)
        
        if '__init__.py' in file_full_path:
            cur_module_full_name = get_dotted_name(
                static_analysis_root, os.path.dirname(file_full_path))
        else:
            cur_module_full_name = get_dotted_name(static_analysis_root,
                                                   file_full_path)
        
        class_count = 0
        inheritance_count = 0

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
                
            class_count += 1
            class_name = node.name
            cur_class_full_name = cur_module_full_name + '.' + class_name
            
            for base in node.bases:
                if not isinstance(base, ast.Name):
                    continue
                    
                base_class_full_name, base_label = self.resolve_base_class_name(base.id)
                
                if cur_class_full_name not in self.class_inherited.keys():
                    self.class_inherited[cur_class_full_name] = []
                self.class_inherited[cur_class_full_name].append(
                    base_class_full_name)
                
                if base_class_full_name:
                    inheritance_count += 1
                    # Use Neo4jIngestor interface
                    try:
                        self.ingestor.ensure_relationship_batch(
                            ("Class", "qualified_name", cur_class_full_name),
                            "INHERITS",
                            ("Class", "qualified_name", base_class_full_name),
                        )
                    except Exception:
                        pass
