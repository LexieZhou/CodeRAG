from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from neo4j import GraphDatabase
from loguru import logger


class Neo4jIngestor:
    """Handles all communication and query execution with the Neo4j database."""

    def __init__(self, uri: str, username: str = "neo4j", password: str = "Lexie_neo4j02", batch_size: int = 1000):
        self._uri = uri
        self._username = username
        self._password = password
        self.batch_size = batch_size
        self.driver = None
        self.node_buffer: list[tuple[str, dict[str, Any]]] = []
        self.relationship_buffer: list[tuple[tuple, str, tuple, dict | None]] = []

    def __enter__(self) -> "Neo4jIngestor":
        logger.info(f"Connecting to Neo4j at {self._uri}...")
        self.driver = GraphDatabase.driver(self._uri, auth=(self._username, self._password))
        # Test connection
        with self.driver.session() as session:
            session.run("RETURN 1")
        logger.info("Successfully connected to Neo4j.")
        return self

    def __exit__(
        self, exc_type: type | None, exc_val: Exception | None, exc_tb: Any
    ) -> None:
        if exc_type:
            logger.error(
                f"An exception occurred: {exc_val}. Flushing remaining items...",
                exc_info=True,
            )
        self.flush_all()
        if self.driver:
            self.driver.close()
            logger.info("\nDisconnected from Neo4j.")

    def _execute_query(self, query: str, params: dict[str, Any] | None = None) -> list:
        if not self.driver:
            raise ConnectionError("Not connected to Neo4j.")
        params = params or {}
        try:
            with self.driver.session() as session:
                result = session.run(query, params)
                return [record.data() for record in result]
        except Exception as e:
            if (
                "already exists" not in str(e).lower()
                and "constraint" not in str(e).lower()
            ):
                logger.error(f"!!! Cypher Error: {e}")
                logger.error(f"    Query: {query}")
                logger.error(f"    Params: {params}")
            raise

    def _execute_batch(self, query: str, params_list: list[dict[str, Any]]) -> None:
        if not self.driver or not params_list:
            return
        try:
            with self.driver.session() as session:
                batch_query = f"UNWIND $batch AS row\n{query}"
                session.run(batch_query, {"batch": params_list})
        except Exception as e:
            if "already exists" not in str(e).lower():
                logger.error(f"!!! Batch Cypher Error: {e}")

    def clean_database(self) -> None:
        logger.info("--- Cleaning database... ---")
        self._execute_query("MATCH (n) DETACH DELETE n")
        logger.info("--- Database cleaned. ---")

    def ensure_constraints(self) -> None:
        logger.info("Ensuring constraints...")
        constraints = {
            "Project": "name",
            "Package": "qualified_name",
            "Folder": "path",
            "Module": "qualified_name",
            "Class": "qualified_name",
            "Function": "qualified_name",
            "Method": "qualified_name",
            "File": "path",
            "ExternalPackage": "name",
        }
        for label, prop in constraints.items():
            try:
                # Neo4j constraint syntax
                constraint_query = f"CREATE CONSTRAINT {label.lower()}_{prop}_unique IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
                self._execute_query(constraint_query)
            except Exception as e:
                if "already exists" not in str(e).lower():
                    logger.warning(f"Could not create constraint for {label}.{prop}: {e}")

    def ensure_node_batch(self, label: str, properties: dict[str, Any]) -> None:
        self.node_buffer.append((label, properties))
        if len(self.node_buffer) >= self.batch_size:
            self.flush_nodes()

    def ensure_relationship_batch(
        self, from_node: tuple, rel_type: str, to_node: tuple, properties: dict | None = None
    ) -> None:
        self.relationship_buffer.append((from_node, rel_type, to_node, properties))
        if len(self.relationship_buffer) >= self.batch_size:
            self.flush_relationships()

    def flush_nodes(self) -> None:
        if not self.node_buffer:
            return

        grouped_nodes = defaultdict(list)
        for label, properties in self.node_buffer:
            # Filter out null/None values to avoid Neo4j errors
            filtered_props = {k: v for k, v in properties.items() if v is not None}
            if filtered_props:  # Only add if there are non-null properties
                grouped_nodes[label].append(filtered_props)

        for label, nodes_list in grouped_nodes.items():
            if not nodes_list:
                continue

            # Build merge query for Neo4j
            props_set = set()
            for node in nodes_list:
                props_set.update(node.keys())

            props_list = list(props_set)
            
            # Use the first property as the merge key (usually 'name' or 'qualified_name')
            merge_key = props_list[0] if props_list else "name"
            
            # Only set properties that exist in each node to avoid null errors
            query = f"""
            MERGE (n:{label} {{{merge_key}: row.{merge_key}}})
            SET n += row
            """
            
            self._execute_batch(query, nodes_list)

        self.node_buffer.clear()

    def flush_relationships(self) -> None:
        if not self.relationship_buffer:
            return

        batch_params = []
        for from_node, rel_type, to_node, properties in self.relationship_buffer:
            # Handle the original Memgraph format: (label, key, value)
            if len(from_node) == 3:
                from_label, from_key, from_value = from_node
                to_label, to_key, to_value = to_node
            else:
                # Handle dictionary format: (label, {properties})
                from_label, from_props = from_node
                to_label, to_props = to_node
                from_key = list(from_props.keys())[0] if from_props else "name"
                to_key = list(to_props.keys())[0] if to_props else "name"
                from_value = from_props.get(from_key)
                to_value = to_props.get(to_key)

            batch_params.append({
                "from_label": from_label,
                "from_key": from_key,
                "from_value": from_value,
                "to_label": to_label,
                "to_key": to_key,
                "to_value": to_value,
                "rel_type": rel_type,
                "rel_props": properties or {}
            })

        if batch_params:
            # Use simpler approach for Neo4j
            for params in batch_params:
                simple_query = f"""
                MATCH (a:{params['from_label']} {{{params['from_key']}: $from_value}})
                MATCH (b:{params['to_label']} {{{params['to_key']}: $to_value}})
                MERGE (a)-[r:{params['rel_type']}]->(b)
                SET r += $rel_props
                """
                try:
                    self._execute_query(simple_query, {
                        "from_value": params["from_value"],
                        "to_value": params["to_value"],
                        "rel_props": params["rel_props"]
                    })
                except Exception as e:
                    logger.warning(f"Failed to create relationship {params['rel_type']}: {e}")

        self.relationship_buffer.clear()

    def flush_all(self) -> None:
        self.flush_nodes()
        self.flush_relationships()
    
    def fetch_all(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute a query and return all results."""
        return self._execute_query(query, params)

    def create_node_immediate(self, label: str, properties: dict[str, Any]) -> None:
        """Create a single node immediately without batching."""
        if not self.driver:
            raise ConnectionError("Not connected to Neo4j.")
        
        # Filter out None/null values like the batch method does
        filtered_props = {k: v for k, v in properties.items() if v is not None}
        
        if not filtered_props:
            logger.warning(f"No valid properties for {label} node, skipping creation")
            return
            
        # Get the merge key (first property)
        merge_key = list(filtered_props.keys())[0]
        merge_value = filtered_props[merge_key]
        
        # Use MERGE pattern like flush_nodes()
        query = f"""
        MERGE (n:{label} {{{merge_key}: $merge_value}})
        SET n += $props
        RETURN n
        """
        
        try:
            self._execute_query(query, {
                "merge_value": merge_value,
                "props": filtered_props
            })
        except Exception as e:
            logger.error(f"✗ Failed to create {label} node {merge_value}: {e}")
            raise

    def create_relationship_immediate(self, from_node: tuple, rel_type: str, to_node: tuple, properties: dict[str, Any] | None = None) -> None:
        """Create a single relationship immediately without batching."""
        if not self.driver:
            raise ConnectionError("Not connected to Neo4j.")
            
        # Handle the original format: (label, key, value)
        if len(from_node) == 3:
            from_label, from_key, from_value = from_node
            to_label, to_key, to_value = to_node
        else:
            # Handle dictionary format: (label, {properties})
            from_label, from_props = from_node
            to_label, to_props = to_node
            from_key = list(from_props.keys())[0] if from_props else "name"
            to_key = list(to_props.keys())[0] if to_props else "name"
            from_value = from_props.get(from_key)
            to_value = to_props.get(to_key)
        
        # Use same pattern as flush_relationships()
        query = f"""
        MATCH (a:{from_label} {{{from_key}: $from_value}})
        MATCH (b:{to_label} {{{to_key}: $to_value}})
        MERGE (a)-[r:{rel_type}]->(b)
        SET r += $rel_props
        RETURN r
        """
        
        try:
            self._execute_query(query, {
                "from_value": from_value,
                "to_value": to_value,
                "rel_props": properties or {}
            })
            # logger.debug(f"✓ Created {rel_type} relationship: {from_label}.{from_value} -> {to_label}.{to_value}")
        except Exception as e:
            logger.error(f"✗ Failed to create {rel_type} relationship {from_label}.{from_value} -> {to_label}.{to_value}: {e}")
            raise

    def export_graph_to_dict(self) -> dict[str, Any]:
        """Export the entire graph to a dictionary format."""
        if not self.driver:
            raise ConnectionError("Not connected to Neo4j.")

        # Get all nodes
        nodes_query = """
        MATCH (n)
        RETURN labels(n) as labels, properties(n) as properties
        """
        nodes_result = self._execute_query(nodes_query)

        # Get all relationships
        rels_query = """
        MATCH (a)-[r]->(b)
        RETURN type(r) as rel_type, 
               properties(r) as rel_properties,
               labels(a) as from_labels, properties(a) as from_properties,
               labels(b) as to_labels, properties(b) as to_properties
        """
        rels_result = self._execute_query(rels_query)

        # Get counts
        node_count_query = "MATCH (n) RETURN count(n) as count"
        rel_count_query = "MATCH ()-[r]->() RETURN count(r) as count"
        
        node_count = self._execute_query(node_count_query)[0]["count"]
        rel_count = self._execute_query(rel_count_query)[0]["count"]

        # Process nodes by label
        nodes_by_label = defaultdict(list)
        for node in nodes_result:
            # Take the first label as primary
            primary_label = node["labels"][0] if node["labels"] else "Unknown"
            nodes_by_label[primary_label].append(node["properties"])

        # Process relationships
        relationships = []
        rel_type_counts = defaultdict(int)
        for rel in rels_result:
            relationships.append({
                "type": rel["rel_type"],
                "properties": rel["rel_properties"],
                "from": {
                    "labels": rel["from_labels"],
                    "properties": rel["from_properties"]
                },
                "to": {
                    "labels": rel["to_labels"],
                    "properties": rel["to_properties"]
                }
            })
            rel_type_counts[rel["rel_type"]] += 1

        return {
            "metadata": {
                "exported_at": datetime.now(UTC).isoformat(),
                "total_nodes": node_count,
                "total_relationships": rel_count,
                "node_labels": {label: len(nodes) for label, nodes in nodes_by_label.items()},
                "relationship_types": dict(rel_type_counts)
            },
            "nodes": dict(nodes_by_label),
            "relationships": relationships
        }


# For backward compatibility, create an alias
MemgraphIngestor = Neo4jIngestor