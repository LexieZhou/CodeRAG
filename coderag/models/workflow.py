"""
Workflow tracking models for real-time progress updates.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


class WorkflowStepType(str, Enum):
    """Types of workflow steps."""
    ITERATION_START = "iteration_start"
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    SUFFICIENCY_CHECK = "sufficiency_check"
    QUERY_REFINEMENT = "query_refinement"
    RESPONSE_GENERATION = "response_generation"
    ITERATION_END = "iteration_end"


class RetrievalDetail(BaseModel):
    """Details about retrieval from each agent."""
    strategy: str = Field(..., description="Retrieval strategy (ngram/embedding/graph)")
    snippets_count: int = Field(..., description="Number of snippets retrieved")
    top_snippets: List[str] = Field(default_factory=list, description="Top snippet names")
    cypher_queries: Optional[List[str]] = Field(None, description="Cypher queries for graph retrieval")
    execution_time: Optional[float] = Field(None, description="Execution time in seconds")


class WorkflowStep(BaseModel):
    """A single step in the workflow."""
    step_type: WorkflowStepType
    iteration: int
    timestamp: datetime = Field(default_factory=datetime.now)
    message: str
    details: Optional[Dict[str, Any]] = None
    sub_steps: List['WorkflowStep'] = Field(default_factory=list)


class WorkflowTracker(BaseModel):
    """Tracks the entire workflow execution."""
    steps: List[WorkflowStep] = Field(default_factory=list)
    current_iteration: int = Field(1)
    
    def add_step(self, step_type: WorkflowStepType, message: str, 
                 details: Optional[Dict[str, Any]] = None) -> WorkflowStep:
        """Add a new workflow step."""
        step = WorkflowStep(
            step_type=step_type,
            iteration=self.current_iteration,
            message=message,
            details=details
        )
        self.steps.append(step)
        return step
    
    def start_iteration(self, iteration: int):
        """Mark the start of a new iteration."""
        self.current_iteration = iteration
        self.add_step(
            WorkflowStepType.ITERATION_START,
            f"Starting iteration {iteration}"
        )
    
    def end_iteration(self, iteration: int, status: str):
        """Mark the end of an iteration."""
        self.add_step(
            WorkflowStepType.ITERATION_END,
            f"Completed iteration {iteration}: {status}"
        )