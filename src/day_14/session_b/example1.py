# Features:
# - Automatic file type detection based on extension
# - Route files to appropriate processors (image, audio, text)
# - LangChain agent integration with OpenAI
# - Tool-based architecture for extensibility

import os
from unittest import result  # Note: This import seems unused
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from transformers import pipeline

# Import the image analysis function from session_a
from day_13.session_a.example1 import analyze_image

# Load environment variables from .env file
from dotenv import load_dotenv

# Load environment variables (API keys, model names, etc.)
load_dotenv()


# Main router class that handles different file types
class SimpleRouter:
    def __init__(self):
        # Dictionary mapping file types to their corresponding processor methods
        # This makes it easy to add new file types and processors
        self.tools = {
            'image': self.process_image,
            'audio': self.process_audio, 
            'text': self.process_text
        }
    
    def detect_input_type(self, file_path):
        # Detect what type of file we received based on file extension
        # Extract the file extension and convert to lowercase for comparison
        extension = os.path.splitext(file_path)[1].lower()
        
        # Check if it's an image file
        if extension in ['.jpg', '.png', '.jpeg']:
            return 'image'
        # Check if it's an audio file
        elif extension in ['.mp3', '.wav']:
            return 'audio'
        # Default to text for any other file type
        else:
            return 'text'
    
    def route_and_process(self, file_path):
        # Main router method - decides which tool to use based on file type
        # This is the main entry point for processing any file
        input_type = self.detect_input_type(file_path)
        processor = self.tools[input_type]  # Get the appropriate processor function
        return processor(file_path)  # Execute the processor and return result
    
    def process_image(self, file_path):
        # Process image files using the analyze_image function from session_a
        print(f"Processing image: {file_path} with vision model")
        return analyze_image(file_path)  # Use the BLIP model for image analysis

    def process_audio(self, file_path):
        # Process audio files - currently just returns a placeholder message
        # In a real implementation, this would use speech-to-text models
        return f"Processing audio: {file_path} with speech-to-text"
    
    def process_text(self, file_path):
        # Process text files - currently just returns a placeholder message
        # In a real implementation, this would read and process the text file
        return f"Processing text: {file_path} with language model"

# ---------------------------------------------
# Usage Examples and Agent Setup

# Basic usage example of the router (commented out for now)
router = SimpleRouter()

# run this first and then add the 
# The router automatically chooses the right tool based on file extension
# result1 = router.route_and_process("data/photo.jpg")     # Uses image processor
# result2 = router.route_and_process("data/speech.mp3")    # Uses audio processor
# result3 = router.route_and_process("data/document.txt")  # Uses text processor

# print(result1)
# print(result2)
# print(result3)

# Create a new router instance for the LangChain agent
router = SimpleRouter()

# Define a LangChain tool that wraps our file processing router
# This decorator makes our function available to the AI agent
@tool
def process_file(file_path: str) -> str:
    # LangChain tool for processing files (images, audio, or text)
    # The agent can call this tool with a file path
    return router.route_and_process(file_path)

# Set up the Large Language Model (LLM) connection
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_NAME"),      # Model name (e.g., "gpt-4", "gpt-3.5-turbo")
    api_key=os.getenv("OPENAI_API_KEY"),       # Your OpenAI API key
    base_url=os.getenv("OPENAI_ENDPOINT"),     # Optional: custom endpoint URL
    temperature=0,                             # Low temperature for consistent results
)

# Create an AI agent using LangGraph (modern LangChain approach)
# The agent can use the process_file tool to handle file processing tasks
agent_executor = create_react_agent(llm, [process_file])

# Main execution block
if __name__ == "__main__":
    # Example: Ask the agent to process a file using natural language
    # The agent will automatically use the process_file tool with the specified path
    result = agent_executor.invoke({
        "messages": [("user", "Process the file data/photo1.jpg")]
    })
    # Print the agent's response (the last message in the conversation)
    print(f"\nResult: {result['messages'][-1].content}\n")
    
 
