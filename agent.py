"""
Intelligent Agent with Wikipedia and News Search capabilities
Uses LangChain and ChatOpenAI to provide comprehensive answers
"""

import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
import wikipedia
import requests
from bs4 import BeautifulSoup
from typing import Optional, List, Dict, Any, Iterator
from duckduckgo_search import DDGS
import json
import time

# Load environment variables
load_dotenv()


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia and return a summary. Useful for getting detailed, factual information about topics, people, places, events, concepts."""
    try:
        # Search for the page
        search_results = wikipedia.search(query, results=3)
        
        if not search_results:
            return f"No Wikipedia results found for '{query}'"
        
        # Get summary of the first result
        try:
            summary = wikipedia.summary(search_results[0], sentences=5)
            page = wikipedia.page(search_results[0])
            
            result = f"**Wikipedia: {page.title}**\n\n"
            result += f"{summary}\n\n"
            result += f"Source: {page.url}\n"
            
            # Add related topics if available
            if len(search_results) > 1:
                result += f"\nRelated topics: {', '.join(search_results[1:])}"
            
            return result
        except wikipedia.DisambiguationError as e:
            # Handle disambiguation pages
            options = e.options[:5]
            return f"Multiple results found for '{query}'. Please be more specific. Options: {', '.join(options)}"
        except wikipedia.PageError:
            return f"Could not find a Wikipedia page for '{query}'"
            
    except Exception as e:
        return f"Error searching Wikipedia: {str(e)}"


@tool
def news_search(query: str) -> str:
    """Search for recent news articles and current events. Useful for finding latest updates and recent news about a topic."""
    try:
        # Use DuckDuckGo News Search as a free alternative
        with DDGS() as ddgs:
            news_results = list(ddgs.news(query, max_results=5))
        
        if not news_results:
            return f"No recent news found for '{query}'"
        
        result = f"**Recent News about '{query}':**\n\n"
        
        for idx, article in enumerate(news_results, 1):
            title = article.get('title', 'No title')
            source = article.get('source', 'Unknown source')
            date = article.get('date', 'Unknown date')
            url = article.get('url', '')
            body = article.get('body', '')
            
            result += f"{idx}. **{title}**\n"
            result += f"   Source: {source} | Date: {date}\n"
            if body:
                result += f"   Summary: {body[:200]}...\n"
            result += f"   URL: {url}\n\n"
        
        return result
        
    except Exception as e:
        return f"Error searching news: {str(e)}"


@tool
def url_scraper(url: str) -> str:
    """Scrape and extract text content from a given URL. Input should be a complete URL starting with http:// or https://"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text(separator='\n', strip=True)
        
        # Clean up the text
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text = '\n'.join(lines)
        
        # Limit the response size
        if len(text) > 2000:
            text = text[:2000] + "..."
        
        return f"**Content from {url}:**\n\n{text}"
        
    except requests.exceptions.RequestException as e:
        return f"Error accessing URL {url}: {str(e)}"
    except Exception as e:
        return f"Error scraping URL: {str(e)}"


class SearchAgent:
    """Main agent class that combines all search tools"""
    
    def __init__(self, model_name: str = "gpt-4o", temperature: float = 0.7, debug_mode: bool = False):
        self.debug_mode = debug_mode  # Enable developer view
        # Define tool schemas for OpenAI function calling
        self.tool_schemas = [
            {
                "type": "function",
                "function": {
                    "name": "wikipedia_search",
                    "description": "Search Wikipedia for detailed factual information about topics, people, places, events, or concepts",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The original search query from the user"
                            },
                            "rewritten_query": {
                                "type": "string",
                                "description": "An optimized, clear search query for Wikipedia (keywords, proper nouns, technical terms)"
                            },
                            "search_intent": {
                                "type": "string",
                                "description": "What specific aspect the user wants to know (e.g., 'definition', 'history', 'how it works', 'applications')"
                            }
                        },
                        "required": ["query", "rewritten_query", "search_intent"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "news_search",
                    "description": "Search for recent news articles and current events about a topic",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The original search query from the user"
                            },
                            "rewritten_query": {
                                "type": "string",
                                "description": "An optimized news search query with relevant keywords"
                            },
                            "time_focus": {
                                "type": "string",
                                "description": "Time relevance: 'latest', 'recent developments', 'breaking news', or 'current year'",
                                "enum": ["latest", "recent_developments", "breaking_news", "current_year"]
                            },
                            "search_intent": {
                                "type": "string",
                                "description": "What news aspect to focus on (e.g., 'announcements', 'research', 'industry trends', 'events')"
                            }
                        },
                        "required": ["query", "rewritten_query", "time_focus", "search_intent"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "url_scraper",
                    "description": "Extract and read content from a specific web URL",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The complete URL to scrape (must start with http:// or https://)"
                            },
                            "content_focus": {
                                "type": "string",
                                "description": "What specific information to extract from the URL (e.g., 'main article', 'key points', 'data/statistics', 'author opinion')"
                            },
                            "purpose": {
                                "type": "string",
                                "description": "Why this URL is being accessed (e.g., 'verify claim', 'get additional context', 'find specific data')"
                            }
                        },
                        "required": ["url", "content_focus", "purpose"]
                    }
                }
            }
        ]
        
        # Initialize the LLM with tool binding
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        ).bind_tools(self.tool_schemas)
        
        # Map tool names to actual functions
        self.tool_functions = {
            "wikipedia_search": wikipedia_search,
            "news_search": news_search,
            "url_scraper": url_scraper
        }
        
        # System message for conversational acknowledgment
        self.system_message = """You are a friendly, intelligent research assistant. 

When a user asks a question:
1. First, provide a brief, warm acknowledgment (1-2 sentences) showing you understand their question
2. Then use the available tools to gather information
3. Finally, provide a comprehensive, well-structured answer based on the information gathered

Be conversational, helpful, and thorough."""
    
    def query(self, question: str, max_iterations: int = 5) -> Iterator[Dict[str, Any]]:
        """
        Process a user query with streaming support using native OpenAI tool calling
        
        Args:
            question: The user's question or search query
            max_iterations: Maximum number of tool calls allowed
            
        Yields:
            Dictionary with streaming events: 
            - {"type": "message", "content": "..."} - Friendly status messages
            - {"type": "answer_chunk", "content": "..."} - Answer content
            - {"type": "answer_end"} - End of answer
            - {"type": "error", "content": "..."} - Errors
        """
        try:
            messages = [
                SystemMessage(content=self.system_message),
                HumanMessage(content=question)
            ]
            
            iteration = 0
            
            while iteration < max_iterations:
                iteration += 1
                
                # Stream response from LLM
                full_response = None
                text_content = ""
                tool_call_chunks = []
                
                # Collect the full response
                for chunk in self.llm.stream(messages):
                    # Stream any text content immediately
                    if hasattr(chunk, 'content') and chunk.content:
                        text_content += chunk.content
                        yield {"type": "message", "content": chunk.content}
                    
                    # Collect tool call chunks
                    if hasattr(chunk, 'tool_call_chunks') and chunk.tool_call_chunks:
                        tool_call_chunks.extend(chunk.tool_call_chunks)
    
                    # Store the last chunk as full response
                    full_response = chunk
                
                # Reconstruct tool calls from chunks
                tool_calls_dict = {}
                for chunk in tool_call_chunks:
                    index = chunk.get('index', 0)
                    if index not in tool_calls_dict:
                        tool_calls_dict[index] = {
                            'name': '',
                            'args': '',
                            'id': chunk.get('id', f'call_{iteration}_{index}')
                        }
                    
                    if 'name' in chunk and chunk['name']:
                        tool_calls_dict[index]['name'] += chunk['name']
                    if 'args' in chunk and chunk['args']:
                        tool_calls_dict[index]['args'] += chunk['args']
                
                # Parse the tool calls
                tool_calls = []
                for tc in tool_calls_dict.values():
                    if tc['name']:
                        try:
                            tool_calls.append({
                                'name': tc['name'],
                                'args': json.loads(tc['args']) if tc['args'] else {},
                                'id': tc['id']
                            })
                        except json.JSONDecodeError:
                            pass
                
                # Add separator after acknowledgment text
                if text_content and iteration == 1:
                    yield {"type": "message", "content": "\n\n"}
                
                # Check if there are tool calls
                if tool_calls:
                    # Execute each tool call
                    tool_messages = []
                    
                    for tool_call in tool_calls:
                        tool_name = tool_call['name']
                        tool_args = tool_call['args']
                        tool_call_id = tool_call.get('id', 'call_' + str(iteration))
                        
                        # Developer view: Show tool call parameters
                        if self.debug_mode:
                            yield {"type": "debug", "content": f"\n🔧 [DEV] Tool Call: {tool_name}\n"}
                            yield {"type": "debug", "content": f"📋 [DEV] Parameters:\n"}
                            for key, value in tool_args.items():
                                yield {"type": "debug", "content": f"   • {key}: {value}\n"}
                            yield {"type": "debug", "content": "\n"}
                        
                        # Execute the tool
                        if tool_name in self.tool_functions:
                            try:
                                # Get the rewritten query (optimized for search)
                                if tool_name == "wikipedia_search":
                                    tool_input = tool_args.get('rewritten_query') or tool_args.get('query')
                                    # Show what we're actually searching for
                                    search_intent = tool_args.get('search_intent', '')
                                    yield {"type": "message", "content": f"🔍 Searching for {search_intent}..."}
                                elif tool_name == "news_search":
                                    tool_input = tool_args.get('rewritten_query') or tool_args.get('query')
                                    time_focus = tool_args.get('time_focus', 'latest')
                                    yield {"type": "message", "content": f"📰 Checking {time_focus} news..."}
                                elif tool_name == "url_scraper":
                                    tool_input = tool_args.get('url')
                                    purpose = tool_args.get('purpose', 'reading content')
                                    yield {"type": "message", "content": f"🌐 {purpose.capitalize()}..."}
                                
                                # Use .invoke() method for StructuredTool objects
                                result = self.tool_functions[tool_name].invoke({"query": tool_input} if tool_input else tool_args)
                                
                                # Show completion
                                yield {"type": "message", "content": " ✓\n"}
                                
                                # Add tool result to messages
                                tool_messages.append(
                                    ToolMessage(
                                        content=str(result),
                                        tool_call_id=tool_call_id
                                    )
                                )
                            except Exception as e:
                                yield {"type": "message", "content": f" ❌\n"}
                                tool_messages.append(
                                    ToolMessage(
                                        content=f"Error: {str(e)}",
                                        tool_call_id=tool_call_id
                                    )
                                )
                        else:
                            yield {"type": "message", "content": f" ❌ Unknown tool\n"}
                    
                    # Add assistant message and tool results
                    messages.append(AIMessage(content=text_content, tool_calls=tool_calls))
                    messages.extend(tool_messages)
                    
                else:
                    # No tool calls - this is the final answer
                    # The text has already been streamed, just signal end
                    yield {"type": "answer_end"}
                    return
            
            # If we exceeded max iterations, ask for final answer
            yield {"type": "message", "content": "\nLet me summarize what I found...\n\n"}
            
            for chunk in self.llm.stream(messages):
                if hasattr(chunk, 'content') and chunk.content:
                    yield {"type": "message", "content": chunk.content}
            
            yield {"type": "answer_end"}
            
        except Exception as e:
            yield {"type": "error", "content": f"Error: {str(e)}"}


def main():
    """Main function to run the agent"""
    
    # Check if API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found in environment variables.")
        print("Please create a .env file with your OpenAI API key.")
        return
    
    print("=" * 60)
    print("🤖 Intelligent Search Agent")
    print("=" * 60)
    print("Ask me anything! Type 'quit' to exit.")
    print("Type 'debug on' to enable developer view\n")
    
    # Initialize the agent with GPT-4
    debug_mode = False
    agent = SearchAgent(model_name="gpt-4o", temperature=0.7, debug_mode=debug_mode)
    
    while True:
        try:
            # Get user input
            user_query = input("\n💬 You: ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\nThank you! Goodbye! 👋")
                break
            
            # Toggle debug mode
            if user_query.lower() == 'debug on':
                debug_mode = True
                agent = SearchAgent(model_name="gpt-4o", temperature=0.7, debug_mode=True)
                print("✅ Developer view enabled")
                continue
            elif user_query.lower() == 'debug off':
                debug_mode = False
                agent = SearchAgent(model_name="gpt-4o", temperature=0.7, debug_mode=False)
                print("✅ Developer view disabled")
                continue
            
            if not user_query:
                continue
            
            print("\n🤖 AI: ", end='', flush=True)
            
            for event in agent.query(user_query):
                event_type = event.get("type")
                
                if event_type == "message":
                    # Friendly status messages and answer content
                    print(event['content'], end='', flush=True)
                
                elif event_type == "debug":
                    # Developer view - show in different color if terminal supports it
                    print(f"\033[90m{event['content']}\033[0m", end='', flush=True)
                
                elif event_type == "answer_end":
                    print("\n")
                
                elif event_type == "error":
                    print(f"❌ {event['content']}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")


if __name__ == "__main__":
    main()
