#!/usr/bin/env python3
"""
Repository Scanner with Claude Agent Architecture
An agent-based system where Claude can use tools to explore and analyze code repositories
"""

import os
import re
import json
import asyncio
import subprocess
import sys
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum
import ast
import logging
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import anthropic
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Claude Agent Repository Scanner")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key Configuration
def get_api_key():
    """Get API key from environment or prompt user"""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not api_key:
        print("\n" + "="*60)
        print("CLAUDE API KEY REQUIRED")
        print("="*60)
        print("\nOption 1: Set environment variable:")
        print('  setx ANTHROPIC_API_KEY "your-api-key-here"')
        print("\nOption 2: Enter it now:")
        api_key = input("  API key: ").strip()
        
        if api_key:
            os.environ["ANTHROPIC_API_KEY"] = api_key
            print("\n✓ API key set")
        else:
            print("\n⚠ No API key - limited functionality")
            return None
    
    return api_key

# Initialize Claude client
api_key = get_api_key()
claude_client = anthropic.Anthropic(api_key=api_key) if api_key else None

# Rate limiter to prevent hitting API limits
class RateLimiter:
    """Simple rate limiter with exponential backoff"""
    def __init__(self):
        self.last_request_time = 0
        self.min_interval = 1.0  # Minimum seconds between requests
        self.backoff_time = 0

    async def wait_if_needed(self):
        """Wait if we need to throttle requests"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        # Add backoff time if we're being rate limited
        wait_time = max(self.min_interval - time_since_last, self.backoff_time)

        if wait_time > 0:
            logger.info(f"⏱️ Rate limiting: waiting {wait_time:.1f}s before next request")
            await asyncio.sleep(wait_time)

        self.last_request_time = time.time()

    def increase_backoff(self):
        """Increase backoff time after rate limit error"""
        self.backoff_time = min(self.backoff_time + 2, 10)  # Max 10 seconds
        logger.warning(f"⚠️ Rate limit hit, increasing backoff to {self.backoff_time}s")

    def reset_backoff(self):
        """Reset backoff after successful request"""
        if self.backoff_time > 0:
            logger.info("✅ Backoff reset")
        self.backoff_time = 0

rate_limiter = RateLimiter()

# ==================== TOOL DEFINITIONS ====================

class ToolType(Enum):
    """Types of tools available to the agent"""
    LIST_FILES = "list_files"
    READ_FILE = "read_file"
    SEARCH_CODE = "search_code"
    FIND_DEFINITION = "find_definition"
    ANALYZE_STRUCTURE = "analyze_structure"
    GREP_PATTERN = "grep_pattern"
    GET_DEPENDENCIES = "get_dependencies"
    GET_FILE_TREE = "get_file_tree"

@dataclass
class ToolResult:
    """Result from a tool execution"""
    success: bool
    data: Any
    error: Optional[str] = None
    metadata: Optional[Dict] = None

@dataclass
class AgentTool:
    """Definition of a tool that the agent can use"""
    name: str
    description: str
    parameters: List[Dict[str, Any]]
    handler: Callable
    
class RepositoryTools:
    """Collection of tools for repository analysis"""

    def __init__(self, repo_path: str, selected_projects: Dict[str, List[str]] = None):
        self.repo_path = Path(repo_path).resolve()
        self.file_cache = {}
        self.ignored_dirs = {
            "node_modules", ".git", "__pycache__", "dist", "build",
            ".next", "coverage", ".pytest_cache", "venv", ".venv"
        }
        self.selected_projects = selected_projects or {"client": [], "database": [], "businessLogic": []}
        self.allowed_paths = self._build_allowed_paths()

    def _build_allowed_paths(self) -> List[Path]:
        """Build list of allowed paths based on selected projects"""
        allowed = []

        # Build allowed paths directly from selected project data
        # Each selected project should have format: {"name": "...", "path": "...", "display": "..."}
        for category, projects in self.selected_projects.items():
            for project in projects:
                if isinstance(project, dict) and "path" in project:
                    # New format: project is a dict with path
                    path = self.repo_path / project["path"]
                elif isinstance(project, str):
                    # Old format: project is just a string name
                    # Try to find it (backward compatibility)
                    path = self._find_project_path(category, project)
                else:
                    continue

                if path and path.exists():
                    allowed.append(path)
                    logger.debug(f"Added allowed path: {path}")

        return allowed

    def _find_project_path(self, category: str, project_name: str) -> Optional[Path]:
        """Find project path for backward compatibility with string selections"""
        # Try common patterns
        patterns = [
            f"Client/{project_name}",
            f"BusinessLogic/{project_name}",
            f"AB5Database/AB5Database/{project_name}",
        ]

        for pattern in patterns:
            path = self.repo_path / pattern
            if path.exists():
                return path

        return None

    def _is_path_allowed(self, path: Path) -> bool:
        """Check if a path is within allowed project directories"""
        # If no projects selected, allow all paths
        if not any(self.selected_projects.values()):
            return True

        # Check if path is within any allowed path
        for allowed_path in self.allowed_paths:
            try:
                path.relative_to(allowed_path)
                return True
            except ValueError:
                continue

        return False

    async def list_files(self, pattern: str = "*", max_files: int = 30) -> ToolResult:
        """List files in the repository matching a pattern (OPTIMIZED)"""
        try:
            files = []
            count = 0
            max_files = min(max_files, 30)  # Force max 30 files

            for file_path in self.repo_path.rglob(pattern):
                # Skip ignored directories
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue

                # Filter by allowed paths
                if not self._is_path_allowed(file_path):
                    continue

                if file_path.is_file() and count < max_files:
                    files.append({
                        "name": file_path.name,  # Just filename, not full path
                        "dir": file_path.parent.name,  # Just parent dir
                        "ext": file_path.suffix
                    })
                    count += 1

            return ToolResult(
                success=True,
                data=files,
                metadata={
                    "found": len(files),
                    "pattern": pattern,
                    "note": f"Limited to {max_files} files"
                }
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
    
    async def get_file_tree(self, max_depth: int = 3) -> ToolResult:
        """Get a tree structure of the repository"""
        try:
            def build_tree(path: Path, current_depth: int = 0) -> Dict:
                if current_depth >= max_depth:
                    return {}
                
                tree = {}
                try:
                    for item in sorted(path.iterdir()):
                        if item.name.startswith('.'):
                            continue
                        if item.name in self.ignored_dirs:
                            continue
                            
                        if item.is_dir():
                            subtree = build_tree(item, current_depth + 1)
                            if subtree:  # Only include non-empty directories
                                tree[item.name] = subtree
                        elif item.is_file():
                            tree[item.name] = {"type": "file", "size": item.stat().st_size}
                except PermissionError:
                    pass
                
                return tree
            
            file_tree = build_tree(self.repo_path)
            
            return ToolResult(
                success=True,
                data=file_tree,
                metadata={"max_depth": max_depth}
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
    
    async def read_file(self, file_path: str, start_line: int = None, end_line: int = None) -> ToolResult:
        """Read content of a specific file"""
        try:
            full_path = self.repo_path / file_path
            
            if not full_path.exists():
                return ToolResult(success=False, data=None, error=f"File not found: {file_path}")
            
            content = full_path.read_text(encoding='utf-8', errors='ignore')
            lines = content.splitlines()
            
            if start_line is not None and end_line is not None:
                lines = lines[start_line-1:end_line]
                content = '\n'.join(lines)
            
            return ToolResult(
                success=True,
                data=content,
                metadata={
                    "file_path": file_path,
                    "total_lines": len(content.splitlines()),
                    "size": len(content)
                }
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
    
    async def search_code(self, query: str, file_pattern: str = "*") -> ToolResult:
        """Search for code patterns across files (OPTIMIZED)"""
        try:
            logger.info(f"OPTIMIZED code search: {query} in {file_pattern}")
            results = []
            files_searched = 0

            # Don't escape the query - allow regex patterns
            try:
                search_pattern = re.compile(query, re.IGNORECASE)
            except:
                # If regex fails, fall back to literal search
                search_pattern = re.compile(re.escape(query), re.IGNORECASE)

            for file_path in self.repo_path.rglob(file_pattern):
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue

                # Filter by allowed paths
                if not self._is_path_allowed(file_path):
                    continue

                if file_path.is_file():
                    files_searched += 1
                    # DRASTICALLY REDUCED: Limit to 50 files to save tokens
                    if files_searched > 50:
                        logger.warning("Reached file limit (50) for code search")
                        break

                    # STOP EARLY if we found enough results
                    if len(results) >= 10:
                        logger.info(f"Found 10 results, stopping search early")
                        break
                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')
                        lines = content.splitlines()
                        
                        for line_num, line in enumerate(lines, 1):
                            if search_pattern.search(line):
                                # REDUCED CONTEXT: Only +/- 1 line instead of 3
                                context_lines = lines[max(0, line_num-1):min(len(lines), line_num+2)]
                                results.append({
                                    "file": file_path.name,  # Just filename, not full path
                                    "line": line_num,
                                    "match": line.strip()[:200],  # Truncate long lines
                                    "context": '\n'.join(l.strip()[:150] for l in context_lines)  # Truncate context
                                })

                                # Stop if we have enough from this file
                                if len(results) >= 10:
                                    break
                    except Exception as e:
                        logger.debug(f"Error reading file {file_path.name}: {e}")
                        continue

            logger.info(f"Code search complete: {len(results)} matches in {files_searched} files")

            return ToolResult(
                success=True,
                data=results[:10],  # REDUCED from 50 to 10 max results
                metadata={
                    "query": query,
                    "total_matches": len(results),
                    "files_searched": files_searched,
                    "showing": min(len(results), 10),
                    "note": "Limited to 10 results for token efficiency"
                }
            )
        except Exception as e:
            logger.error(f"Code search error: {e}")
            return ToolResult(success=False, data=None, error=str(e))
    
    async def find_definition(self, name: str, type: str = "any") -> ToolResult:
        """Find function, class, or variable definitions"""
        try:
            results = []
            
            # Patterns for different definition types
            patterns = {
                "function": [
                    rf"def\s+{name}\s*\(",  # Python
                    rf"function\s+{name}\s*\(",  # JavaScript
                    rf"const\s+{name}\s*=\s*\(",  # JS arrow function
                    rf"let\s+{name}\s*=\s*\(",  # JS arrow function
                ],
                "class": [
                    rf"class\s+{name}[\s:\(]",  # Python/JS/TS
                ],
                "variable": [
                    rf"^\s*{name}\s*=",  # Python
                    rf"(?:const|let|var)\s+{name}\s*=",  # JavaScript
                ]
            }
            
            if type == "any":
                search_patterns = sum(patterns.values(), [])
            else:
                search_patterns = patterns.get(type, [])
            
            for file_path in self.repo_path.rglob("*"):
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue

                # Filter by allowed paths
                if not self._is_path_allowed(file_path):
                    continue

                if file_path.is_file() and file_path.suffix in {'.py', '.js', '.ts', '.jsx', '.tsx', '.cs', '.vb'}:
                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')
                        lines = content.splitlines()
                        
                        for line_num, line in enumerate(lines, 1):
                            for pattern in search_patterns:
                                if re.search(pattern, line):
                                    results.append({
                                        "file": str(file_path.relative_to(self.repo_path)),
                                        "line": line_num,
                                        "type": self._detect_definition_type(line),
                                        "definition": line.strip(),
                                        "context": '\n'.join(lines[max(0, line_num-1):min(len(lines), line_num+10)])
                                    })
                    except:
                        continue
            
            return ToolResult(
                success=True,
                data=results,
                metadata={"searched_for": name, "type": type}
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
    
    def _detect_definition_type(self, line: str) -> str:
        """Detect the type of definition from a line of code"""
        if re.search(r'\bdef\s+\w+\s*\(', line):
            return "function"
        elif re.search(r'\bclass\s+\w+', line):
            return "class"
        elif re.search(r'\bfunction\s+\w+', line):
            return "function"
        elif re.search(r'(?:const|let|var)\s+\w+\s*=\s*(?:\(|async)', line):
            return "function"
        else:
            return "variable"
    
    async def analyze_structure(self) -> ToolResult:
        """Analyze the overall structure of the repository"""
        try:
            structure = {
                "languages": {},
                "directories": [],
                "main_files": [],
                "config_files": [],
                "test_files": [],
                "total_files": 0,
                "total_lines": 0
            }
            
            # Language extensions mapping
            lang_map = {
                '.py': 'Python',
                '.js': 'JavaScript',
                '.ts': 'TypeScript',
                '.jsx': 'React JSX',
                '.tsx': 'React TSX',
                '.java': 'Java',
                '.cpp': 'C++',
                '.c': 'C',
                '.go': 'Go',
                '.rs': 'Rust',
                '.rb': 'Ruby',
                '.php': 'PHP'
            }
            
            for item in self.repo_path.rglob("*"):
                if any(ignored in item.parts for ignored in self.ignored_dirs):
                    continue

                # Filter by allowed paths
                if not self._is_path_allowed(item):
                    continue

                if item.is_dir():
                    structure["directories"].append(str(item.relative_to(self.repo_path)))
                elif item.is_file():
                    structure["total_files"] += 1
                    
                    # Count language files
                    ext = item.suffix.lower()
                    if ext in lang_map:
                        lang = lang_map[ext]
                        structure["languages"][lang] = structure["languages"].get(lang, 0) + 1
                    
                    # Identify important files
                    name = item.name.lower()
                    if name in ['main.py', 'app.py', 'index.js', 'index.ts', 'main.go', 'main.rs']:
                        structure["main_files"].append(str(item.relative_to(self.repo_path)))
                    elif name in ['package.json', 'requirements.txt', 'cargo.toml', 'go.mod']:
                        structure["config_files"].append(str(item.relative_to(self.repo_path)))
                    elif 'test' in name or 'spec' in name:
                        structure["test_files"].append(str(item.relative_to(self.repo_path)))
            
            return ToolResult(
                success=True,
                data=structure,
                metadata={"repo_path": str(self.repo_path)}
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
    
    async def analyze_database_schema(self, file_pattern: str = "*.sql", lightweight: bool = True) -> ToolResult:
        """Analyze database schema files for tables and columns (optimized for token efficiency)"""
        try:
            logger.info(f"Starting OPTIMIZED database schema analysis")
            schema_info = {
                "tables": [],  # Changed to simple list for lightweight mode
                "table_count": 0
            }

            # SQL Server patterns with brackets: CREATE TABLE [schema].[tablename]
            table_pattern = re.compile(
                r'CREATE\s+TABLE\s+(?:\[?\w+\]?\.)?\[?(\w+)\]?\s*\(',
                re.IGNORECASE
            )

            # For full mode: extract columns
            column_pattern = re.compile(
                r'\[(\w+)\]\s+(\w+(?:\s*\([^)]+\))?)',
                re.IGNORECASE
            )

            file_count = 0
            search_paths = [
                "AB5Database/AB5Database/AB3/Tables",
                "AB5Database/AB5Audit/dbo/Tables",
                "AB5Database/AB5Database/dbo/Tables"
            ]

            # Only search in Tables folders for efficiency
            for search_path in search_paths:
                tables_dir = self.repo_path / search_path
                if not tables_dir.exists():
                    continue

                for file_path in tables_dir.glob("*.sql"):
                    if file_count >= 30:  # DRASTICALLY reduced from 100
                        logger.warning(f"Reached file limit (30) for database schema analysis")
                        break

                    # Filter by allowed paths
                    if not self._is_path_allowed(file_path):
                        continue

                    file_count += 1
                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')

                        # Find CREATE TABLE statements
                        match = table_pattern.search(content)
                        if match:
                            table_name = match.group(1)

                            if lightweight:
                                # LIGHTWEIGHT MODE: Just table name and first 5 columns
                                columns = []
                                for col_match in list(column_pattern.finditer(content))[:5]:
                                    columns.append(f"{col_match.group(1)} {col_match.group(2)}")

                                schema_info["tables"].append({
                                    "name": table_name,
                                    "sample_columns": columns,  # Only first 5
                                    "file": file_path.name
                                })
                            else:
                                # FULL MODE: All columns
                                columns = []
                                for col_match in column_pattern.finditer(content):
                                    col_name = col_match.group(1)
                                    col_type = col_match.group(2)
                                    if col_name.upper() not in ['PRIMARY', 'FOREIGN', 'UNIQUE', 'INDEX', 'KEY', 'CONSTRAINT']:
                                        columns.append(f"{col_name} {col_type}")

                                schema_info["tables"].append({
                                    "name": table_name,
                                    "columns": columns,
                                    "file": file_path.name
                                })

                            schema_info["table_count"] += 1

                    except Exception as e:
                        logger.debug(f"Error reading file {file_path.name}: {e}")
                        continue

            logger.info(f"Database schema analysis complete: {schema_info['table_count']} tables found")

            # AGGRESSIVE LIMIT: Max 20 tables to prevent token overflow
            if len(schema_info["tables"]) > 20:
                logger.warning(f"Limiting results to 20 tables (found {len(schema_info['tables'])})")
                schema_info["tables"] = schema_info["tables"][:20]
                schema_info["note"] = f"Showing first 20 of {schema_info['table_count']} tables. Use more specific search."

            return ToolResult(
                success=True,
                data=schema_info,
                metadata={
                    "total_tables": schema_info["table_count"],
                    "files_scanned": file_count,
                    "mode": "lightweight" if lightweight else "full"
                }
            )
        except Exception as e:
            logger.error(f"Database schema analysis error: {e}")
            return ToolResult(success=False, data=None, error=str(e))

    async def find_table(self, table_name: str) -> ToolResult:
        """Find a specific database table and return its columns (MOST EFFICIENT for single table queries)"""
        try:
            logger.info(f"Finding specific table: {table_name}")

            # SQL Server pattern for CREATE TABLE
            table_pattern = re.compile(
                rf'CREATE\s+TABLE\s+(?:\[?\w+\]?\.)?\[?{re.escape(table_name)}\]?\s*\(',
                re.IGNORECASE
            )
            column_pattern = re.compile(r'\[(\w+)\]\s+(\w+(?:\s*\([^)]+\))?)', re.IGNORECASE)

            search_paths = [
                "AB5Database/AB5Database/AB3/Tables",
                "AB5Database/AB5Audit/dbo/Tables",
                "AB5Database/AB5Database/dbo/Tables"
            ]

            for search_path in search_paths:
                tables_dir = self.repo_path / search_path
                if not tables_dir.exists():
                    continue

                # Look for files that might contain this table
                for file_path in tables_dir.glob(f"*{table_name}*.sql"):
                    if not self._is_path_allowed(file_path):
                        continue

                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')

                        if table_pattern.search(content):
                            # Found the table!
                            columns = []
                            for col_match in column_pattern.finditer(content):
                                col_name = col_match.group(1)
                                col_type = col_match.group(2)
                                if col_name.upper() not in ['PRIMARY', 'FOREIGN', 'UNIQUE', 'INDEX', 'KEY', 'CONSTRAINT']:
                                    columns.append({
                                        "name": col_name,
                                        "type": col_type
                                    })

                            logger.info(f"Found table {table_name} with {len(columns)} columns")

                            return ToolResult(
                                success=True,
                                data={
                                    "table": table_name,
                                    "columns": columns,
                                    "file": file_path.name
                                },
                                metadata={"column_count": len(columns)}
                            )
                    except Exception as e:
                        logger.debug(f"Error reading {file_path.name}: {e}")
                        continue

            # Not found
            return ToolResult(
                success=False,
                data=None,
                error=f"Table '{table_name}' not found in database schema"
            )
        except Exception as e:
            logger.error(f"Error finding table: {e}")
            return ToolResult(success=False, data=None, error=str(e))

    async def get_dependencies(self) -> ToolResult:
        """Extract project dependencies from config files"""
        try:
            dependencies = {
                "python": [],
                "javascript": [],
                "other": []
            }
            
            # Check for Python dependencies
            req_file = self.repo_path / "requirements.txt"
            if req_file.exists():
                content = req_file.read_text()
                dependencies["python"] = [line.strip() for line in content.splitlines() if line.strip() and not line.startswith('#')]
            
            # Check for JavaScript dependencies
            package_file = self.repo_path / "package.json"
            if package_file.exists():
                content = json.loads(package_file.read_text())
                if "dependencies" in content:
                    dependencies["javascript"].extend(list(content["dependencies"].keys()))
                if "devDependencies" in content:
                    dependencies["javascript"].extend(list(content["devDependencies"].keys()))
            
            return ToolResult(
                success=True,
                data=dependencies,
                metadata={"found_configs": []}
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

# ==================== AGENT IMPLEMENTATION ====================

class ClaudeAgent:
    """Agent that uses Claude to analyze repositories with tools"""

    def __init__(self, repo_path: str, selected_projects: Dict[str, List[str]] = None):
        self.repo_path = repo_path
        self.selected_projects = selected_projects or {"client": [], "database": [], "businessLogic": []}
        self.tools = RepositoryTools(repo_path, selected_projects)
        self.conversation_history = []
        self.available_tools = self._register_tools()

    def update_context(self, selected_projects: Dict[str, List[str]]):
        """Update the context filtering based on new project selection"""
        self.selected_projects = selected_projects
        self.tools = RepositoryTools(self.repo_path, selected_projects)
        
    def _register_tools(self) -> Dict[str, AgentTool]:
        """Register all available tools"""
        return {
            "list_files": AgentTool(
                name="list_files",
                description="List files in the repository matching a pattern",
                parameters=[
                    {"name": "pattern", "type": "string", "default": "*"},
                    {"name": "max_files", "type": "integer", "default": 100}
                ],
                handler=self.tools.list_files
            ),
            "read_file": AgentTool(
                name="read_file",
                description="Read the content of a specific file",
                parameters=[
                    {"name": "file_path", "type": "string", "required": True},
                    {"name": "start_line", "type": "integer", "optional": True},
                    {"name": "end_line", "type": "integer", "optional": True}
                ],
                handler=self.tools.read_file
            ),
            "search_code": AgentTool(
                name="search_code",
                description="Search for code patterns across the repository",
                parameters=[
                    {"name": "query", "type": "string", "required": True},
                    {"name": "file_pattern", "type": "string", "default": "*"}
                ],
                handler=self.tools.search_code
            ),
            "find_definition": AgentTool(
                name="find_definition",
                description="Find function, class, or variable definitions",
                parameters=[
                    {"name": "name", "type": "string", "required": True},
                    {"name": "type", "type": "string", "default": "any", "options": ["function", "class", "variable", "any"]}
                ],
                handler=self.tools.find_definition
            ),
            "analyze_structure": AgentTool(
                name="analyze_structure",
                description="Analyze the overall structure and composition of the repository",
                parameters=[],
                handler=self.tools.analyze_structure
            ),
            "analyze_database_schema": AgentTool(
                name="analyze_database_schema",
                description="List all available database tables (use this to browse). Returns max 20 tables. For specific table details, use find_table instead.",
                parameters=[
                    {"name": "file_pattern", "type": "string", "default": "*.sql"}
                ],
                handler=self.tools.analyze_database_schema
            ),
            "find_table": AgentTool(
                name="find_table",
                description="Find a SPECIFIC table by name and get ALL its columns. MOST EFFICIENT for questions about a specific table (e.g., 'show columns from patient table'). Use this when the user asks about a specific table.",
                parameters=[
                    {"name": "table_name", "type": "string", "required": True, "description": "The exact table name to find (e.g., 'C1_PATIENT_t' or 'PATIENT')"}
                ],
                handler=self.tools.find_table
            ),
            "get_dependencies": AgentTool(
                name="get_dependencies",
                description="Get project dependencies from configuration files",
                parameters=[],
                handler=self.tools.get_dependencies
            ),
            "get_file_tree": AgentTool(
                name="get_file_tree",
                description="Get a tree structure view of the repository",
                parameters=[
                    {"name": "max_depth", "type": "integer", "default": 3}
                ],
                handler=self.tools.get_file_tree
            )
        }
    
    def _build_tools_for_api(self) -> List[Dict]:
        """Build tool definitions for Claude API"""
        api_tools = []
        for name, tool in self.available_tools.items():
            # Build parameter schema
            properties = {}
            required = []

            for param in tool.parameters:
                param_name = param["name"]
                param_type = param["type"]

                # Map types to JSON schema types
                type_mapping = {
                    "string": "string",
                    "integer": "integer",
                    "boolean": "boolean"
                }

                properties[param_name] = {
                    "type": type_mapping.get(param_type, "string"),
                    "description": param.get("description", f"The {param_name} parameter")
                }

                if param.get("required", False):
                    required.append(param_name)

                if "default" in param:
                    properties[param_name]["default"] = param["default"]

                if "options" in param:
                    properties[param_name]["enum"] = param["options"]

            api_tools.append({
                "name": name,
                "description": tool.description,
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            })

        return api_tools
    
    async def _execute_tool(self, tool_name: str, parameters: Dict) -> ToolResult:
        """Execute a tool with given parameters"""
        if tool_name not in self.available_tools:
            return ToolResult(success=False, data=None, error=f"Unknown tool: {tool_name}")
        
        tool = self.available_tools[tool_name]
        try:
            result = await tool.handler(**parameters)
            return result
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
    
    async def process_query(self, query: str, websocket=None, manager=None) -> str:
        """Process a user query using tools and Claude with native tool calling"""

        if not claude_client:
            return "⚠️ Claude API not configured. Please set your ANTHROPIC_API_KEY."

        # Check for cancellation
        def is_cancelled():
            if manager and self.repo_path in manager.cancel_flags:
                return manager.cancel_flags[self.repo_path]
            return False

        try:
            # Build tools for API
            api_tools = self._build_tools_for_api()

            # Conversation messages
            messages = [
                {
                    "role": "user",
                    "content": f"""Answer this question about the code repository: {query}

**CRITICAL RULES**:
- Maximum 3 tool calls - be VERY selective!
- Stop after getting useful information - don't over-search

**TOOL SELECTION GUIDE** (choose the MOST EFFICIENT one):
- find_table: For questions about A SPECIFIC TABLE (e.g., "show columns from X table"). USE THIS FIRST for table questions!
- analyze_database_schema: Only to LIST all tables, not for specific table details
- search_code: Search for code patterns (limit: 10 results)
- read_file: Read one specific file
- list_files: Find files (limit: 30 files)

**For database questions**:
1. If asking about a SPECIFIC table → use find_table with table name
2. If asking "what tables exist" → use analyze_database_schema
3. Do NOT use both tools for the same question!

Answer based on what you find - even if incomplete. Users prefer quick partial answers over exhaustive searches."""
                }
            ]

            # Track tool usage for user display
            tools_used = []
            max_iterations = 3  # DRASTICALLY reduced for token efficiency
            iteration = 0

            while iteration < max_iterations:
                iteration += 1

                # Check for cancellation
                if is_cancelled():
                    logger.info("Query cancelled by user")
                    return "⚠️ Query was cancelled."

                # Apply rate limiting
                await rate_limiter.wait_if_needed()

                # Call Claude with tools
                try:
                    response = claude_client.messages.create(
                        model="claude-3-5-haiku-20241022",  # Using cheaper Haiku model
                        max_tokens=1024,  # DRASTICALLY REDUCED from 2000 to save tokens
                        tools=api_tools,
                        messages=messages
                    )
                    rate_limiter.reset_backoff()
                except anthropic.RateLimitError as e:
                    rate_limiter.increase_backoff()
                    logger.error(f"Rate limit error: {e}")
                    return f"⚠️ **API Rate Limit Exceeded**\n\nYour query used too many tokens. Please try:\n- Breaking your question into smaller parts\n- Waiting a minute before trying again\n- Using more specific queries\n\nTools used so far: {', '.join(tools_used) if tools_used else 'none'}"
                except Exception as e:
                    logger.error(f"API error: {e}")
                    raise

                # Check if Claude wants to use tools
                if response.stop_reason == "tool_use":
                    # Process all tool calls in this response
                    assistant_content = []
                    tool_results_content = []

                    for content_block in response.content:
                        if content_block.type == "text":
                            assistant_content.append(content_block)
                        elif content_block.type == "tool_use":
                            tool_name = content_block.name
                            tool_input = content_block.input
                            tool_id = content_block.id

                            logger.info(f"🔧 Claude is using tool: {tool_name} with input: {tool_input}")
                            tools_used.append(tool_name)

                            # Send tool usage update to frontend
                            if websocket and manager:
                                try:
                                    await manager.send_json(websocket, {
                                        'type': 'tool_usage',
                                        'tool': tool_name
                                    })
                                except:
                                    pass  # Don't fail if websocket send fails

                            # Check for cancellation before executing tool
                            if is_cancelled():
                                logger.info("Query cancelled before tool execution")
                                return "⚠️ Query was cancelled."

                            # Execute the tool
                            result = await self._execute_tool(tool_name, tool_input)

                            # AGGRESSIVE truncation for Claude (save tokens!)
                            if result.success:
                                data = result.data

                                # MUCH MORE AGGRESSIVE truncation
                                if isinstance(data, str):
                                    # Strings: max 2000 chars (reduced from 5000)
                                    if len(data) > 2000:
                                        data = data[:2000] + "\n...[truncated]"
                                elif isinstance(data, list):
                                    # Lists: max 8 items (reduced from 20)
                                    if len(data) > 8:
                                        data = data[:8] + [{"note": f"...{len(data) - 8} more items hidden"}]
                                    # Also truncate long strings in list items
                                    for i, item in enumerate(data):
                                        if isinstance(item, dict):
                                            for k, v in item.items():
                                                if isinstance(v, str) and len(v) > 300:
                                                    item[k] = v[:300] + "..."
                                elif isinstance(data, dict):
                                    # Dicts: limit string values to 300 chars
                                    for k, v in list(data.items()):
                                        if isinstance(v, str) and len(v) > 300:
                                            data[k] = v[:300] + "..."
                                        elif isinstance(v, list) and len(v) > 8:
                                            data[k] = v[:8]

                                tool_result_content = {
                                    "data": data,
                                    "metadata": result.metadata
                                }
                            else:
                                tool_result_content = {
                                    "error": result.error
                                }

                            tool_results_content.append({
                                "type": "tool_result",
                                "tool_use_id": tool_id,
                                "content": json.dumps(tool_result_content, default=str)
                            })

                            assistant_content.append(content_block)

                    # Add assistant's response and tool results to conversation
                    messages.append({
                        "role": "assistant",
                        "content": assistant_content
                    })

                    messages.append({
                        "role": "user",
                        "content": tool_results_content
                    })

                    # Continue the loop to get Claude's next response
                    continue

                elif response.stop_reason == "end_turn":
                    # Claude is done, extract final answer
                    final_text = ""
                    for content_block in response.content:
                        if content_block.type == "text":
                            final_text += content_block.text

                    # Prepend tool usage info if tools were used
                    if tools_used:
                        unique_tools = list(dict.fromkeys(tools_used))  # Remove duplicates, preserve order
                        tools_str = ", ".join(unique_tools)
                        final_text = f"🔧 **Tools used:** {tools_str}\n\n{final_text}"

                    return final_text
                else:
                    # Unexpected stop reason
                    logger.warning(f"Unexpected stop reason: {response.stop_reason}")
                    return f"⚠️ Unexpected response from Claude (stop_reason: {response.stop_reason})"

            # Reached max iterations
            logger.warning(f"Maximum iterations ({max_iterations}) reached. Tools used: {tools_used}")
            final_message = f"⚠️ Query reached the {max_iterations}-tool limit for token efficiency.\n\n"
            final_message += f"Tools used: {', '.join(set(tools_used))}\n\n"
            final_message += "To get better results:\n"
            final_message += "- Ask a more specific question (e.g., 'show columns from PATIENT table' instead of 'show all tables')\n"
            final_message += "- Select fewer projects in the context filter\n"
            final_message += "- Break complex questions into smaller parts"
            return final_message

        except Exception as e:
            logger.error(f"Agent error: {e}")
            logger.error(traceback.format_exc())
            return f"❌ Error during analysis: {str(e)}"

# ==================== WEB SERVER ====================

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.agents: Dict[str, ClaudeAgent] = {}
        self.cancel_flags: Dict[str, bool] = {}
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("WebSocket connection established")
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        logger.info("WebSocket connection closed")
    
    async def send_json(self, websocket: WebSocket, data: dict):
        await websocket.send_json(data)
    
    async def handle_message(self, websocket: WebSocket, message: dict):
        """Handle incoming WebSocket messages"""
        action = message.get('action')

        try:
            if action == 'initialize':
                await self.initialize_agent(websocket, message)
            elif action == 'query':
                await self.process_agent_query(websocket, message)
            elif action == 'tool':
                await self.execute_tool(websocket, message)
            elif action == 'update_context':
                await self.update_agent_context(websocket, message)
            elif action == 'cancel':
                await self.cancel_query(websocket, message)
            else:
                await self.send_json(websocket, {
                    'type': 'error',
                    'message': f'Unknown action: {action}'
                })
        except Exception as e:
            logger.error(f"Error handling message: {e}")
            await self.send_json(websocket, {
                'type': 'error',
                'message': str(e)
            })

    async def cancel_query(self, websocket: WebSocket, message: dict):
        """Cancel an ongoing query"""
        repo_path = message.get('repo_path')
        self.cancel_flags[repo_path] = True
        logger.info(f"Cancel flag set for {repo_path}")
        await self.send_json(websocket, {
            'type': 'cancelled',
            'message': 'Query cancellation requested'
        })
    
    def discover_repository_structure(self, repo_path: str) -> dict:
        """Dynamically discover the actual repository structure"""
        base_path = Path(repo_path)
        structure = {
            "client": [],
            "businessLogic": [],
            "database": []
        }

        # Discover Client projects
        client_path = base_path / "Client"
        if client_path.exists():
            for item in sorted(client_path.iterdir()):
                if item.is_dir() and not item.name.startswith('.'):
                    structure["client"].append({
                        "name": item.name,
                        "path": f"Client/{item.name}",
                        "display": item.name
                    })

        # Discover BusinessLogic projects
        bl_path = base_path / "BusinessLogic"
        if bl_path.exists():
            for item in sorted(bl_path.iterdir()):
                if item.is_dir() and not item.name.startswith('.') and item.name != "packages":
                    structure["businessLogic"].append({
                        "name": item.name,
                        "path": f"BusinessLogic/{item.name}",
                        "display": item.name
                    })

        # Discover Database structure (schemas)
        db_path = base_path / "AB5Database" / "AB5Database"
        if db_path.exists():
            for schema in sorted(db_path.iterdir()):
                if schema.is_dir() and not schema.name.startswith('.') and schema.name not in ["bin", "obj", "packages"]:
                    # Check for Tables, Views, Stored Procedures, Functions
                    for subitem in ["Tables", "Views", "Stored Procedures", "Functions"]:
                        sub_path = schema / subitem
                        if sub_path.exists():
                            structure["database"].append({
                                "name": f"{schema.name}_{subitem.replace(' ', '')}",
                                "path": f"AB5Database/AB5Database/{schema.name}/{subitem}",
                                "display": f"{schema.name} / {subitem}"
                            })

        return structure

    async def initialize_agent(self, websocket: WebSocket, message: dict):
        """Initialize an agent for a repository"""
        repo_path = message.get('repo_path')
        selected_projects = message.get('selected_projects', {"client": [], "database": [], "businessLogic": []})

        if not repo_path or not Path(repo_path).exists():
            await self.send_json(websocket, {
                'type': 'error',
                'message': 'Invalid repository path'
            })
            return

        # Create agent with selected projects
        agent = ClaudeAgent(repo_path, selected_projects)
        self.agents[repo_path] = agent

        # Get initial structure
        structure = await agent.tools.analyze_structure()

        # DYNAMICALLY discover project structure
        project_structure = self.discover_repository_structure(repo_path)

        logger.info(f"Discovered structure: {len(project_structure['client'])} client projects, "
                   f"{len(project_structure['businessLogic'])} business logic projects, "
                   f"{len(project_structure['database'])} database items")

        await self.send_json(websocket, {
            'type': 'initialized',
            'repo_path': repo_path,
            'structure': structure.data if structure.success else None,
            'tools': list(agent.available_tools.keys()),
            'projectStructure': project_structure
        })

    async def update_agent_context(self, websocket: WebSocket, message: dict):
        """Update the context filtering for an existing agent"""
        repo_path = message.get('repo_path')
        selected_projects = message.get('selected_projects', {"client": [], "database": [], "businessLogic": []})

        if repo_path not in self.agents:
            await self.send_json(websocket, {
                'type': 'error',
                'message': 'Agent not initialized for this repository'
            })
            return

        # Update agent's context
        agent = self.agents[repo_path]
        agent.update_context(selected_projects)

        await self.send_json(websocket, {
            'type': 'context_updated',
            'message': 'Search context updated successfully',
            'selected_count': sum(len(projects) for projects in selected_projects.values())
        })
    
    async def process_agent_query(self, websocket: WebSocket, message: dict):
        """Process a query using the agent"""
        repo_path = message.get('repo_path')
        query = message.get('query')

        if repo_path not in self.agents:
            await self.send_json(websocket, {
                'type': 'error',
                'message': 'Agent not initialized for this repository'
            })
            return

        agent = self.agents[repo_path]

        # Clear any existing cancel flag
        self.cancel_flags[repo_path] = False

        # Send processing status
        await self.send_json(websocket, {
            'type': 'processing',
            'message': 'Agent is analyzing your query...'
        })

        try:
            # Process with agent and pass websocket for real-time updates
            response = await agent.process_query(query, websocket, self)

            # Check if cancelled
            if self.cancel_flags.get(repo_path, False):
                await self.send_json(websocket, {
                    'type': 'response',
                    'query': query,
                    'response': '⚠️ Query was cancelled by user.'
                })
                self.cancel_flags[repo_path] = False
                return

            await self.send_json(websocket, {
                'type': 'response',
                'query': query,
                'response': response
            })
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            logger.error(traceback.format_exc())
            await self.send_json(websocket, {
                'type': 'error',
                'message': f'Error processing query: {str(e)}'
            })
    
    async def execute_tool(self, websocket: WebSocket, message: dict):
        """Execute a specific tool directly"""
        repo_path = message.get('repo_path')
        tool_name = message.get('tool_name')
        parameters = message.get('parameters', {})
        
        if repo_path not in self.agents:
            await self.send_json(websocket, {
                'type': 'error',
                'message': 'Agent not initialized'
            })
            return
        
        agent = self.agents[repo_path]
        result = await agent._execute_tool(tool_name, parameters)
        
        await self.send_json(websocket, {
            'type': 'tool_result',
            'tool': tool_name,
            'result': asdict(result)
        })

# Initialize connection manager
manager = ConnectionManager()

# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for agent communication"""
    await manager.connect(websocket)
    
    try:
        while True:
            data = await websocket.receive_json()
            await manager.handle_message(websocket, data)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "agent_enabled": claude_client is not None,
        "timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("CLAUDE AGENT REPOSITORY SCANNER")
    print("="*60)
    
    if not claude_client:
        print("\n⚠️  Running without Claude - limited functionality")
    else:
        print("\n✅ Claude Agent ready")
    
    print("\n🚀 Starting server on http://localhost:8000")
    print("📡 WebSocket: ws://localhost:8000/ws")
    print("\n✓ Server running. Press Ctrl+C to stop.")
    print("="*60 + "\n")
    
    try:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            reload=False,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n\nShutting down...")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        traceback.print_exc()
        input("\nPress Enter to exit...")
        sys.exit(1)