
from groq import Groq
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage

# --- Configuration ---
# It's best practice to load your API key from an environment variable
# for security. Create a file named .env with:
# GROQ_API_KEY="your_api_key_here"
# You can get a free key from https://console.groq.com/keys
try:
    # If you are not using a .env file, you can comment out the next line
    # and set the api_key directly in the Groq client.
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("dotenv library not found, please install it with 'pip install python-dotenv' or set the GROQ_API_KEY environment variable manually.")


# --- Groq API Client ---
# The client automatically looks for the GROQ_API_KEY in your environment.
# If you want to set it manually, use: client = Groq(api_key="YOUR_KEY")
try:
    client = Groq()
except Exception as e:
    print(f"Error initializing Groq client: {e}")
    print("Please ensure your GROQ_API_KEY is set correctly in your environment variables.")
    exit()

# --- Conversation Memory ---
# This object will store the chat history.
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

def format_history_for_groq(chat_history):
    """
    Converts Langchain message objects into the dictionary format Groq expects.
    """
    formatted_messages = []
    for message in chat_history:
        if isinstance(message, HumanMessage):
            formatted_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AIMessage):
            formatted_messages.append({"role": "assistant", "content": message.content})
    return formatted_messages

def run_chatbot():
    """Main function to run the chatbot loop."""
    print("✅ Simple Chatbot is running (type 'exit' to quit)")

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                print("🤖 Goodbye!")
                break

            # Load the past conversation from memory
            chat_history = memory.load_memory_variables({}).get("chat_history", [])

            # Format the history and add the new user message
            messages_for_api = format_history_for_groq(chat_history)
            messages_for_api.append({"role": "user", "content": user_input})

            # Get the AI's response from Groq
            chat_completion = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages_for_api,
                temperature=0.7,
            )

            # Extract and print the answer
            ai_response = chat_completion.choices[0].message.content
            print(f"AI: {ai_response}")

            # Update the conversation memory with the latest exchange
            memory.save_context({"input": user_input}, {"output": ai_response})

        except Exception as e:
            print(f"\nAn error occurred: {e}")
            print("Please check your API key and network connection.")
            break

if __name__ == "__main__":
    run_chatbot()
