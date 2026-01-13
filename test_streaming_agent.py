"""
Test LangChain create_agent with proper streaming support
Based on official LangChain documentation: https://docs.langchain.com/oss/python/langchain/agents

Key points from documentation:
- Use stream_mode="values" to get full state at each step
- Access latest message via chunk["messages"][-1]
- Messages can be AIMessage (with tool_calls or content), ToolMessage, etc.
- Final answer is an AIMessage with content and no active tool_calls
"""

import os
import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import wikipedia
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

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

def run_query(agent, question: str):
    """Run a single query through the agent and stream the response with TRUE streaming"""
    # Use stream_mode=["messages", "updates"] for TRUE token streaming + tool call detection
    # messages: streams (token, metadata) tuples - TRUE token-by-token streaming
    # updates: streams completed messages with tool calls
    from langchain_core.messages import AIMessageChunk, ToolMessage
    
    tool_calls_seen = set()
    
    for stream_mode, data in agent.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode=["messages", "updates"]  # TRUE streaming + tool call detection
    ):
        if stream_mode == "messages":
            # TRUE STREAMING: Stream tokens immediately as they arrive
            token, metadata = data
            
            if isinstance(token, AIMessageChunk):
                # Stream content_blocks (as per LangChain docs)
                if hasattr(token, 'content_blocks') and token.content_blocks:
                    for block in token.content_blocks:
                        if isinstance(block, dict) and block.get('type') == 'text':
                            text = block.get('text', '')
                            if text:
                                print(text, end="", flush=True)
                        elif isinstance(block, str):
                            print(block, end="", flush=True)
                # Fallback to text attribute
                elif hasattr(token, 'text') and token.text:
                    print(token.text, end="", flush=True)
                # Fallback to content attribute
                elif hasattr(token, 'content'):
                    if isinstance(token.content, str) and token.content:
                        print(token.content, end="", flush=True)
                    elif isinstance(token.content, list):
                        for block in token.content:
                            if isinstance(block, dict) and block.get('type') == 'text':
                                print(block.get('text', ''), end="", flush=True)
                            elif isinstance(block, str):
                                print(block, end="", flush=True)
        
        elif stream_mode == "updates":
            # Handle tool calls and completed messages
            for source, update in data.items():
                if source == "model" and isinstance(update, dict):
                    if "messages" in update:
                        # Check ALL messages, not just the latest, to catch acknowledgments
                        for msg in update["messages"]:
                            if isinstance(msg, AIMessage):
                                # If message has content but no tool_calls yet, it's likely an acknowledgment
                                # Content should already be streamed via "messages" mode
                                # But we add a newline before tool calls if content exists
                                has_content = hasattr(msg, 'content') and msg.content and len(msg.content.strip()) > 0
                                has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
                                
                                # If message has both content and tool_calls, ensure newline before tool call message
                                if has_content and has_tool_calls:
                                    # Content is streaming, just ensure we have space before tool call
                                    pass
                                
                                # Show tool call progress
                                if has_tool_calls:
                                    for tool_call in msg.tool_calls:
                                        tool_name = tool_call.get('name', '')
                                        if tool_name and tool_name not in tool_calls_seen:
                                            tool_calls_seen.add(tool_name)
                                            
                                            # Show friendly progress messages
                                            if "wikipedia" in tool_name.lower():
                                                print(f"\n🔍 Searching Wikipedia...", end="", flush=True)
                                            elif "news" in tool_name.lower():
                                                print(f"\n📰 Checking latest news...", end="", flush=True)
                                            elif "url" in tool_name.lower() or "scraper" in tool_name.lower():
                                                print(f"\n🌐 Reading article...", end="", flush=True)
                                            else:
                                                print(f"\n🔧 Calling tool: {tool_name}...", end="", flush=True)
                                            
                                            print(" ✓\n", end="", flush=True)
                
                elif source == "tools":
                    # Tool execution completed
                    pass
    
    print("\n")  # New line after streaming completes


def main():
    """Main function to run the agent interactively"""
    
    # Check if API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found in environment variables.")
        print("Please create a .env file with your OpenAI API key.")
        return
    
    print("=" * 70)
    print("🤖 LangChain Streaming Agent")
    print("=" * 70)
    print("Ask me anything! Type 'quit' to exit.\n")
    
    # Create the agent (ensure your model supports streaming)
    agent = create_agent(
        model=ChatOpenAI(
            model="gpt-4o",
            streaming=True, 
            openai_api_key=os.getenv("OPENAI_API_KEY")
        ),
        tools=[wikipedia_search, news_search, url_scraper],
        system_prompt="""You are a friendly, intelligent research assistant.

            IMPORTANT: When a user asks a question, you MUST:
            1. ALWAYS start with a brief, warm acknowledgment (1-2 sentences) showing you understand their question
            2. THEN use the available tools to gather information
            3. Finally, provide a comprehensive, well-structured answer

            Example of good acknowledgment: "That's a great question! Let me search for that information for you."

            Be conversational, helpful, and always acknowledge the user's question before using tools."""
                            )
    
    while True:
        try:
            # Get user input
            user_query = input("\n💬 You: ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\nThank you! Goodbye! 👋")
                break
            
            if not user_query:
                continue
            
            print("\n🤖 AI: ", end='', flush=True)
            
            # Run the query
            run_query(agent, user_query)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
