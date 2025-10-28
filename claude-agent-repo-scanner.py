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

        # Map project names to actual directory paths
        project_mappings = {
            "client": {
                "AB3exe": "Client/AB3exe",
                "AB4Dashboard": "Client/AB4Dashboard",
                "AB4PatientList": "Client/AB4PatientList",
                "AB4Documents": "Client/AB4Documents",
                "AB4Prescriptions": "Client/AB4Prescriptions",
                "AB4Laboratory": "Client/AB4Laboratory",
                "AB4Emergency": "Client/AB4Emergency",
                "AB4Operations": "Client/AB4Operations",
                "AB4BloodBank": "Client/AB4BloodBank",
            },
            "database": {
                "AB5Database": "AB5Database/AB5Database",
                "Tables": "AB5Database/AB5Database/Tables",
                "StoredProcedures": "AB5Database/AB5Database/StoredProcedures",
                "Views": "AB5Database/AB5Database/Views",
                "Functions": "AB5Database/AB5Database/Functions",
            },
            "businessLogic": {
                "PatientManagement": "BusinessLogic/PatientManagement",
                "LaboratoryLogic": "BusinessLogic/Laboratory",
                "DocumentManagement": "BusinessLogic/Documents",
                "AuthenticationLogic": "BusinessLogic/Authentication",
                "PrescriptionManagement": "BusinessLogic/Prescriptions",
                "EmergencyLogic": "BusinessLogic/Emergency",
                "OperationsLogic": "BusinessLogic/Operations",
                "BloodBankLogic": "BusinessLogic/BloodBank",
            }
        }

        # Build allowed paths based on selections
        for category, projects in self.selected_projects.items():
            if category in project_mappings:
                for project in projects:
                    if project in project_mappings[category]:
                        path = self.repo_path / project_mappings[category][project]
                        if path.exists():
                            allowed.append(path)

        return allowed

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

    async def list_files(self, pattern: str = "*", max_files: int = 100) -> ToolResult:
        """List files in the repository matching a pattern"""
        try:
            files = []
            count = 0

            for file_path in self.repo_path.rglob(pattern):
                # Skip ignored directories
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue

                # Filter by allowed paths
                if not self._is_path_allowed(file_path):
                    continue

                if file_path.is_file() and count < max_files:
                    files.append({
                        "path": str(file_path.relative_to(self.repo_path)),
                        "size": file_path.stat().st_size,
                        "extension": file_path.suffix
                    })
                    count += 1
            
            return ToolResult(
                success=True,
                data=files,
                metadata={"total_found": len(files), "pattern": pattern}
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
        """Search for code patterns across files"""
        try:
            logger.info(f"Searching for code pattern: {query} in files matching: {file_pattern}")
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
                    # Limit to 200 files to prevent timeout
                    if files_searched > 200:
                        logger.warning("Reached file limit (200) for code search")
                        break
                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')
                        lines = content.splitlines()
                        
                        for line_num, line in enumerate(lines, 1):
                            if search_pattern.search(line):
                                results.append({
                                    "file": str(file_path.relative_to(self.repo_path)),
                                    "line": line_num,
                                    "content": line.strip(),
                                    "context": '\n'.join(lines[max(0, line_num-3):min(len(lines), line_num+2)])
                                })
                    except Exception as e:
                        logger.debug(f"Error reading file {file_path}: {e}")
                        continue

            logger.info(f"Code search complete: {len(results)} matches found in {files_searched} files")

            return ToolResult(
                success=True,
                data=results[:50],  # Limit to 50 results
                metadata={
                    "query": query,
                    "total_matches": len(results),
                    "files_searched": files_searched,
                    "showing": min(len(results), 50)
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
    
    async def analyze_database_schema(self, file_pattern: str = "*.sql") -> ToolResult:
        """Analyze database schema files for tables and columns"""
        try:
            logger.info(f"Starting database schema analysis with pattern: {file_pattern}")
            schema_info = {
                "tables": {},
                "views": [],
                "indexes": [],
                "migrations": []
            }

            # Patterns for SQL table definitions
            table_pattern = re.compile(r'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?["`]?(\w+)["`]?\s*\((.*?)\);', re.IGNORECASE | re.DOTALL)
            column_pattern = re.compile(r'["`]?(\w+)["`]?\s+(\w+(?:\([^)]+\))?)[^,]*', re.IGNORECASE)

            file_count = 0
            for file_path in self.repo_path.rglob(file_pattern):
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue

                # Filter by allowed paths
                if not self._is_path_allowed(file_path):
                    continue

                if file_path.is_file():
                    file_count += 1
                    if file_count > 100:  # Limit to 100 files to prevent timeout
                        logger.warning(f"Reached file limit (100) for database schema analysis")
                        break
                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')
                        
                        # Find all CREATE TABLE statements
                        tables = table_pattern.findall(content)
                        for table_name, table_def in tables:
                            columns = []
                            # Parse columns from table definition
                            for col_match in column_pattern.finditer(table_def):
                                col_name = col_match.group(1)
                                col_type = col_match.group(2)
                                if col_name.upper() not in ['PRIMARY', 'FOREIGN', 'UNIQUE', 'INDEX', 'KEY', 'CONSTRAINT']:
                                    columns.append({
                                        "name": col_name,
                                        "type": col_type
                                    })
                            
                            schema_info["tables"][table_name] = {
                                "columns": columns,
                                "file": str(file_path.relative_to(self.repo_path))
                            }
                        
                        # Check for migrations
                        if 'migration' in file_path.name.lower():
                            schema_info["migrations"].append(str(file_path.relative_to(self.repo_path)))
                    except Exception as e:
                        logger.warning(f"Error reading file {file_path}: {e}")
                        continue

            logger.info(f"Found {len(schema_info['tables'])} tables so far from SQL files")

            # Also check for ORM model definitions (Python/Django/SQLAlchemy)
            for file_path in self.repo_path.rglob("models.py"):
                if not self._is_path_allowed(file_path):
                    continue
                try:
                    content = file_path.read_text(encoding='utf-8', errors='ignore')
                    
                    # Django model pattern
                    django_model = re.compile(r'class\s+(\w+)\(.*Model.*\):(.*?)(?=class|\Z)', re.DOTALL)
                    field_pattern = re.compile(r'(\w+)\s*=\s*models\.(\w+Field)\(')
                    
                    for model_match in django_model.finditer(content):
                        model_name = model_match.group(1)
                        model_body = model_match.group(2)
                        
                        columns = []
                        for field_match in field_pattern.finditer(model_body):
                            columns.append({
                                "name": field_match.group(1),
                                "type": field_match.group(2)
                            })
                        
                        if columns:
                            schema_info["tables"][model_name] = {
                                "columns": columns,
                                "file": str(file_path.relative_to(self.repo_path)),
                                "type": "Django Model"
                            }
                except Exception as e:
                    logger.warning(f"Error reading models file {file_path}: {e}")
                    continue

            # Limit the number of tables returned to prevent token overflow
            if len(schema_info["tables"]) > 50:
                logger.warning(f"Limiting database schema results to 50 tables (found {len(schema_info['tables'])})")
                # Keep only first 50 tables
                schema_info["tables"] = dict(list(schema_info["tables"].items())[:50])

            logger.info(f"Database schema analysis complete: {len(schema_info['tables'])} tables")

            return ToolResult(
                success=True,
                data=schema_info,
                metadata={
                    "total_tables": len(schema_info["tables"]),
                    "files_scanned": file_count
                }
            )
        except Exception as e:
            logger.error(f"Database schema analysis error: {e}")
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
                description="Analyze database schema, tables, and columns from SQL files or ORM models",
                parameters=[
                    {"name": "file_pattern", "type": "string", "default": "*.sql"}
                ],
                handler=self.tools.analyze_database_schema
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
                    "content": f"""Analyze the code repository to answer this question: {query}

**IMPORTANT**: You have a maximum of 5 tool calls to answer this question. Be efficient!

Guidelines:
1. Use the most appropriate tool(s) to find the information
2. For database queries, use analyze_database_schema first
3. For code search, be specific with your search terms
4. Provide an answer based on the tool results - don't keep searching indefinitely
5. If you can't find something after 2-3 tools, say so and provide what you did find

Available tools and when to use them:
- analyze_database_schema: Find database tables and columns
- search_code: Search for specific code patterns or text
- read_file: Read a specific file you already know about
- list_files: Find files matching a pattern
- find_definition: Find where functions/classes are defined"""
                }
            ]

            # Track tool usage for user display
            tools_used = []
            max_iterations = 5  # Reduced to prevent getting stuck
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
                        model="claude-haiku-4-5-20251001",
                        max_tokens=2000,  # Reduced to limit token usage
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

                            # Format result for Claude (truncate large responses to save tokens)
                            if result.success:
                                data = result.data

                                # Truncate large data to prevent token overflow
                                if isinstance(data, str) and len(data) > 5000:
                                    data = data[:5000] + "\n...[truncated for length]"
                                elif isinstance(data, list) and len(data) > 20:
                                    data = data[:20] + [{"truncated": f"...and {len(data) - 20} more items"}]
                                elif isinstance(data, dict):
                                    # For dict, limit string values
                                    data = {k: (v[:500] + "..." if isinstance(v, str) and len(v) > 500 else v)
                                           for k, v in data.items()}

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
            final_message = f"⚠️ The query took too many steps to complete (max {max_iterations} iterations).\n\n"
            final_message += f"Tools used: {', '.join(set(tools_used))}\n\n"
            final_message += "Try:\n"
            final_message += "- Asking a more specific question\n"
            final_message += "- Selecting fewer projects in the context filter\n"
            final_message += "- Breaking your question into smaller parts"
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

        # Build project structure information
        project_structure = {
            "client": ["AB3exe", "AB4Dashboard", "AB4PatientList", "AB4Documents", "AB4Prescriptions",
                      "AB4Laboratory", "AB4Emergency", "AB4Operations", "AB4BloodBank"],
            "database": ["AB5Database", "Tables", "StoredProcedures", "Views", "Functions"],
            "businessLogic": ["PatientManagement", "LaboratoryLogic", "DocumentManagement", "AuthenticationLogic",
                            "PrescriptionManagement", "EmergencyLogic", "OperationsLogic", "BloodBankLogic"]
        }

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