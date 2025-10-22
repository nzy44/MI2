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
from typing import List, Dict, Any, Optional, Callable, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum
import ast
import logging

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
    
    def __init__(self, repo_path: str):
        self.repo_path = Path(repo_path).resolve()
        self.file_cache = {}
        self.ignored_dirs = {
            "node_modules", ".git", "__pycache__", "dist", "build",
            ".next", "coverage", ".pytest_cache", "venv", ".venv"
        }
    
    async def list_files(self, pattern: str = "*", max_files: int = 100) -> ToolResult:
        """List files in the repository matching a pattern"""
        try:
            files = []
            count = 0
            
            for file_path in self.repo_path.rglob(pattern):
                # Skip ignored directories
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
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
            results = []
            # Don't escape the query - allow regex patterns
            try:
                search_pattern = re.compile(query, re.IGNORECASE)
            except:
                # If regex fails, fall back to literal search
                search_pattern = re.compile(re.escape(query), re.IGNORECASE)
            
            for file_path in self.repo_path.rglob(file_pattern):
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue
                    
                if file_path.is_file():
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
                    except:
                        continue
            
            return ToolResult(
                success=True,
                data=results[:50],  # Limit to 50 results
                metadata={"query": query, "total_matches": len(results)}
            )
        except Exception as e:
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
                    
                if file_path.is_file() and file_path.suffix in {'.py', '.js', '.ts', '.jsx', '.tsx'}:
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
            schema_info = {
                "tables": {},
                "views": [],
                "indexes": [],
                "migrations": []
            }
            
            # Patterns for SQL table definitions
            table_pattern = re.compile(r'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?["`]?(\w+)["`]?\s*\((.*?)\);', re.IGNORECASE | re.DOTALL)
            column_pattern = re.compile(r'["`]?(\w+)["`]?\s+(\w+(?:\([^)]+\))?)[^,]*', re.IGNORECASE)
            
            for file_path in self.repo_path.rglob(file_pattern):
                if any(ignored in file_path.parts for ignored in self.ignored_dirs):
                    continue
                    
                if file_path.is_file():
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
                    except:
                        continue
            
            # Also check for ORM model definitions (Python/Django/SQLAlchemy)
            for file_path in self.repo_path.rglob("models.py"):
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
                except:
                    continue
            
            return ToolResult(
                success=True,
                data=schema_info,
                metadata={"total_tables": len(schema_info["tables"])}
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))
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

# ==================== AGENT IMPLEMENTATION ====================

class ClaudeAgent:
    """Agent that uses Claude to analyze repositories with tools"""
    
    def __init__(self, repo_path: str):
        self.tools = RepositoryTools(repo_path)
        self.conversation_history = []
        self.available_tools = self._register_tools()
        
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
    
    def _build_tools_description(self) -> str:
        """Build a description of available tools for Claude"""
        tools_desc = []
        for name, tool in self.available_tools.items():
            params = ", ".join([f"{p['name']}: {p['type']}" for p in tool.parameters])
            tools_desc.append(f"- {name}({params}): {tool.description}")
        return "\n".join(tools_desc)
    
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
    
    def _parse_tool_calls(self, response: str) -> List[Tuple[str, Dict]]:
        """Parse tool calls from Claude's response"""
        tool_calls = []
        
        # Look for tool calls in the format: TOOL[tool_name](param1=value1, param2=value2)
        pattern = r'TOOL\[(\w+)\]\((.*?)\)'
        matches = re.findall(pattern, response)
        
        for tool_name, params_str in matches:
            # Parse parameters
            parameters = {}
            if params_str:
                # Simple parameter parsing (can be improved)
                param_pairs = params_str.split(',')
                for pair in param_pairs:
                    if '=' in pair:
                        key, value = pair.split('=', 1)
                        key = key.strip()
                        value = value.strip().strip('"\'')
                        
                        # Try to parse as integer
                        try:
                            value = int(value)
                        except:
                            pass
                        
                        parameters[key] = value
            
            tool_calls.append((tool_name, parameters))
        
        return tool_calls
    
    async def process_query(self, query: str) -> str:
        """Process a user query using tools and Claude"""
        
        if not claude_client:
            return "⚠️ Claude API not configured. Please set your ANTHROPIC_API_KEY."
        
        # Build the prompt with tool descriptions
        tools_desc = self._build_tools_description()
        
        prompt = f"""You are an AI agent analyzing a code repository. You have access to these tools:

{tools_desc}

To use a tool, write it in this EXACT format on its own line:
EXECUTE: tool_name | param1=value1, param2=value2

For example:
EXECUTE: search_code | query=CREATE TABLE
EXECUTE: read_file | file_path=models.py
EXECUTE: analyze_database_schema | file_pattern=*.sql

IMPORTANT: 
- Always use tools to gather information before answering
- For database/table questions, use analyze_database_schema
- For code questions, use search_code or find_definition
- You can use multiple tools in sequence

User Query: {query}

First, explain what tools you'll use and why, then execute them."""

        try:
            # Initial response from Claude with tool strategy
            response = claude_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=2000,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            initial_response = response.content[0].text
            
            # Parse and execute tool calls with improved regex
            tool_pattern = r'EXECUTE:\s*(\w+)\s*\|\s*([^\n]*)'
            tool_calls = re.findall(tool_pattern, initial_response)
            
            tool_results = []
            
            for tool_name, params_str in tool_calls:
                # Parse parameters
                parameters = {}
                if params_str.strip():
                    # Split by comma, but respect quotes
                    param_pairs = re.findall(r'(\w+)\s*=\s*([^,]+?)(?:,|$)', params_str)
                    for key, value in param_pairs:
                        # Clean up the value
                        value = value.strip().strip('"\'')
                        # Try to convert to appropriate type
                        if value.isdigit():
                            value = int(value)
                        elif value.lower() in ['true', 'false']:
                            value = value.lower() == 'true'
                        parameters[key] = value
                
                logger.info(f"Executing tool: {tool_name} with params: {parameters}")
                result = await self._execute_tool(tool_name, parameters)
                tool_results.append({
                    "tool": tool_name,
                    "parameters": parameters,
                    "result": result
                })
            
            # Build context with tool results
            context = "=== Tool Execution Results ===\n\n"
            
            for tr in tool_results:
                context += f"**Tool: {tr['tool']}**\n"
                context += f"Parameters: {tr['parameters']}\n"
                
                if tr["result"].success:
                    # Format the data nicely
                    data = tr["result"].data
                    
                    # Special formatting for database schema
                    if tr['tool'] == 'analyze_database_schema' and isinstance(data, dict):
                        if data.get('tables'):
                            context += "\n**Database Tables Found:**\n"
                            for table_name, table_info in data['tables'].items():
                                context += f"\n📊 Table: `{table_name}` (in {table_info.get('file', 'unknown')})\n"
                                context += "  Columns:\n"
                                for col in table_info.get('columns', []):
                                    context += f"    - {col['name']}: {col['type']}\n"
                        else:
                            context += "No database tables found.\n"
                    else:
                        # General data formatting
                        data_str = json.dumps(data, indent=2) if isinstance(data, (dict, list)) else str(data)
                        if len(data_str) > 3000:
                            data_str = data_str[:3000] + "\n...[truncated]"
                        context += f"Result:\n```json\n{data_str}\n```\n"
                    
                    if tr["result"].metadata:
                        context += f"Metadata: {tr['result'].metadata}\n"
                else:
                    context += f"Error: {tr['result'].error}\n"
                
                context += "\n---\n\n"
            
            # If no tools were executed, try to help Claude understand
            if not tool_results:
                context = """No tools were executed. Let me try to help you use the tools properly.

For your query about tables/columns, you should use:
EXECUTE: analyze_database_schema | file_pattern=*.sql

Or to search for specific patterns:
EXECUTE: search_code | query=CREATE TABLE

Please let me rephrase your question with proper tool usage."""
            
            # Final analysis with tool results
            final_prompt = f"""Based on the tool results below, provide a comprehensive answer to the user's query.

Original User Query: {query}

{context}

Instructions:
1. If asking about database tables/columns, list them clearly with all columns
2. Include specific file references and line numbers where relevant
3. Format code examples properly
4. If no relevant information was found, suggest alternative searches

Provide a clear, detailed answer using the information gathered from the tools."""

            final_response = claude_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=4000,
                messages=[
                    {"role": "user", "content": final_prompt}
                ]
            )
            
            # Prepend tool usage info if tools were used
            result_text = final_response.content[0].text
            if tool_results:
                tools_used = ", ".join([tr['tool'] for tr in tool_results])
                result_text = f"🔧 **Tools used:** {tools_used}\n\n{result_text}"
            
            return result_text
            
        except Exception as e:
            logger.error(f"Agent error: {e}")
            return f"❌ Error during analysis: {str(e)}"

# ==================== WEB SERVER ====================

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.agents: Dict[str, ClaudeAgent] = {}
    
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
    
    async def initialize_agent(self, websocket: WebSocket, message: dict):
        """Initialize an agent for a repository"""
        repo_path = message.get('repo_path')
        
        if not repo_path or not Path(repo_path).exists():
            await self.send_json(websocket, {
                'type': 'error',
                'message': 'Invalid repository path'
            })
            return
        
        # Create agent
        agent = ClaudeAgent(repo_path)
        self.agents[repo_path] = agent
        
        # Get initial structure
        structure = await agent.tools.analyze_structure()
        
        await self.send_json(websocket, {
            'type': 'initialized',
            'repo_path': repo_path,
            'structure': structure.data if structure.success else None,
            'tools': list(agent.available_tools.keys())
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
        
        # Send processing status
        await self.send_json(websocket, {
            'type': 'processing',
            'message': 'Agent is analyzing your query...'
        })
        
        # Process with agent
        response = await agent.process_query(query)
        
        await self.send_json(websocket, {
            'type': 'response',
            'query': query,
            'response': response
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