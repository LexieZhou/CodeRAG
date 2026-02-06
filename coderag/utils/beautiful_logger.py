"""
Beautiful and concise logging system combining Rich and Loguru for CodeRAG.
Focuses on essential information only: queries, results, and key metrics.
"""
from typing import Optional, List, Dict, Any
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.box import ROUNDED, MINIMAL
from rich.rule import Rule

# Initialize Rich console
console = Console()

# Color themes
THEMES = {
    "query": {
        "text": "yellow",
        "cypher": "dodger_blue1", 
        "refined": "cyan",
        "embedding": "light_sky_blue3",
        "ngram": "medium_purple"
    },
    "status": {
        "success": "green",
        "warning": "yellow",
        "error": "red",
        "info": "blue",
        "debug": "dim white"
    },
    "confidence": {
        "high": "green",
        "medium": "yellow", 
        "low": "red"
    }
}

class BeautifulLogger:
    """Concise logger with Rich formatting - focuses on essential information only."""
    
    def __init__(self):
        self.console = Console()
        # Extensive list of patterns to suppress for cleaner output
        self.suppress_patterns = [
            "HTTP Request:",
            "Sending request to",
            "Response received",
            "Loading model",
            "Initializing",
            "Creating Pydantic agent",
            "Agent created",
            "Running agent",
            "Agent run completed",
            "Fetching",
            "Processing",
            "Calculating",
            "Starting retrieval",
            "Completed retrieval",
            "Executing",
            "Building",
            "Constructing",
            "Preparing",
            "Setting up",
            "Connecting to",
            "Connected to",
            "Loading embeddings",
            "Embedding model",
            "Created collection",
            "Added to collection",
            "Querying collection",
            "Retrieved from",
            "Stored in",
            "Writing to",
            "Reading from",
            "Parsing",
            "Analyzing",
            "Extracting",
            "Validating",
            "Checking",
            "Verifying",
            "Debug:",
            "Trace:",
            "Verbose:",
        ]
    
    def should_suppress(self, message: str) -> bool:
        """Check if message should be suppressed."""
        return any(pattern in message for pattern in self.suppress_patterns)
    
    def query_panel(self, query: str, query_type: str = "text", 
                   title: Optional[str] = None) -> None:
        """Display query in a compact, beautiful panel."""
        color = THEMES["query"].get(query_type.lower(), "white")
        
        emoji_map = {
            "text": "🔍",
            "cypher": "💎",
            "refined": "🌟",
            "embedding": "🧠",
            "ngram": "📝"
        }
        emoji = emoji_map.get(query_type.lower(), "📋")
        
        # Compact title
        if not title:
            title = f"{emoji} {query_type.upper()}"
        
        # Use plain text for all queries (no syntax highlighting)
        # Escape any potential markup to avoid accidental coloring
        escaped_query = query.replace("[", "\\[").replace("]", "\\]")
        content = Text(escaped_query, style=f"bold {color}", no_wrap=False)
        
        panel = Panel(
            content,
            title=f"[bold {color}]{title}[/bold {color}]",
            title_align="left",  # Align title to the left
            border_style=color,
            box=MINIMAL if query_type != "cypher" else ROUNDED,
            padding=(0, 1),
            expand=False,
            width=None  # Let it auto-size based on content
        )
        
        self.console.print(panel)
    
    
    def iteration_header(self, current: int, total: int) -> None:
        """Display iteration header as a full section divider."""
        # Full section line with iteration info
        self.console.print(Rule(f"[bold cyan]ITERATION {current}/{total}[/bold cyan]", style="cyan"))
    
    
    def confidence_panel(self, confidence: int, status: str, explanation: str = None) -> None:
        """Display confidence with visual indicators (1-5 scale matching existing system)."""
        # Match existing emoji logic from main orchestrator
        if confidence >= 4:
            emoji = "🟢"
            color = "green"
        elif confidence == 3:
            emoji = "🟡"
            color = "yellow"
        else:
            emoji = "🔴"
            color = "red"
        
        # Format status
        status_text = status.upper() if status else "UNKNOWN"
        
        # Build content
        content = f"{emoji} Confidence: [{color}]{confidence}/5 [/{color}]   Status: {status_text}"
        
        # Add explanation if provided
        if explanation:
            wrapped_explanation = "\n   ".join(explanation.split(". "))
            content += f"\n   [dim]{wrapped_explanation}[/dim]"
        
        # Simple inline display without panel for cleaner logs
        self.console.print(content)
    
    
    def section_divider(self, title: Optional[str] = None, 
                       style: str = "blue") -> None:
        """Print a section divider."""
        if title:
            self.console.print(Rule(f"[bold {style}]{title}[/bold {style}]", 
                                   style=style))
        else:
            self.console.print(Rule(style=style))
    
    def status_message(self, message: str, status: str = "info") -> None:
        """Display status message with appropriate styling."""
        color = THEMES["status"].get(status.lower(), "white")
        
        emoji_map = {
            "success": "✅ ",
            "warning": "⚠️ ",
            "error": "❌ ",
            "info": "",
            "debug": "🔍 "
        }
        emoji = emoji_map.get(status.lower(), "📌")
        
        self.console.print(f"{emoji} [{color}]{message}[/{color}]")
    

# Global logger instance
beautiful_logger = BeautifulLogger()

def configure_beautiful_logging(level: str = "INFO", debug: bool = False):
    """
    Configure Loguru with Rich handler for beautiful output.
    """
    logger.remove()
    
    def format_message(record):
        """Custom format function for Loguru that uses Rich."""
        # Skip suppressed messages by not printing them
        if beautiful_logger.should_suppress(record["message"]):
            return ""  # Return empty string instead of None
        
        # Format based on level
        level = record["level"].name
        
        if level == "DEBUG" and not debug:
            return ""  # Return empty string instead of None
        
        # Escape the message to prevent Rich from interpreting markup
        # This prevents patterns like "e:e" from being colored
        from rich.text import Text
        escaped_message = Text.from_markup(record["message"]).plain
        
        # Return formatted message for Rich to handle
        time_str = record["time"].strftime("%H:%M:%S")
        
        if level in ["ERROR", "CRITICAL"]:
            return f"[red bold]{time_str}[/red bold] [red]✗[/red] {escaped_message}"
        elif level == "WARNING":
            return f"[yellow]{time_str}[/yellow] [yellow]⚠[/yellow] {escaped_message}"
        elif level == "SUCCESS":
            return f"[green]{time_str}[/green] [green]✓[/green] {escaped_message}"
        elif level == "INFO":
            return f"[blue]{time_str}[/blue] [blue]ℹ[/blue] {escaped_message}"
        else:  # DEBUG, TRACE
            return f"[dim]{time_str} 🔍 {escaped_message}[/dim]"
    
    # Add Rich handler with filter
    def rich_sink(message):
        formatted = format_message(message.record)
        if formatted:  # Only print non-empty messages
            console.print(formatted)  # Remove end="" to add newline
    
    logger.add(
        rich_sink,
        format="{message}",  # Use simple format, we handle formatting in format_message
        level=level if not debug else "DEBUG",
        colorize=False,  # Rich handles colors
        filter=lambda record: not beautiful_logger.should_suppress(record["message"])
    )
    
    # Add file handler for complete logs
    logger.add(
        "logs/coderag_{time:YYYY-MM-DD}.log",
        rotation="1 day",
        retention="7 days",
        level="DEBUG",
        format="{time} | {level} | {name}:{function}:{line} | {message}"
    )

# Convenience functions
def log_query(query: str, query_type: str = "text"):
    """Log a query with beautiful formatting."""
    beautiful_logger.query_panel(query, query_type)

def log_iteration(current: int, total: int):
    """Log iteration progress."""
    beautiful_logger.iteration_header(current, total)

def log_confidence(confidence: int, status: str, explanation: str = None):
    """Log confidence assessment (1-5 scale)."""
    beautiful_logger.confidence_panel(confidence, status, explanation)


def log_status(message: str, status: str = "info"):
    """Log status message."""
    beautiful_logger.status_message(message, status)


def log_section(title: str):
    """Create a section divider."""
    beautiful_logger.section_divider(title)

