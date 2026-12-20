import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("base_url")
)


messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Your name is Ajay. Introduce yourself when asked."
    }
]


total_tokens=0

def bot(message):
    global total_tokens
    messages.append({
        "role": "user",
        "content": message
    })
#
    response = llm.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages
    )

    response_text = response.choices[0].message.content
    messages.append({"role":"assistant",    "content":response_text}),
    total_tokens=total_tokens+response.usage.total_tokens
    return response_text


def chat():
    while True:
        user_input = input(
            "Ask Something : (type q to terminate)").strip().lower()
        if user_input == "q":
            print("good luck")
            break

        bot_answer = bot(user_input)
        print(bot_answer)


def main():
    chat()
    print(f"total consumed tokens : {total_tokens}")
    # Put your program's main logic here


# Every Python file has a built-in variable called __name__.
#
# - If you run this file directly (python myfile.py),
#   Python sets __name__ to "__main__".
#
# - If another file imports this file (import myfile),
#   __name__ is set to the module's name ("myfile"), not "__main__".
#
# So this check means: "Only run main() when this file is run directly,
# not when it is imported by another file."
if __name__ == "__main__":
    main()

    # mostly we will be using Groq provider as it free and open source. and most important to run a model in our machine we need a good hardware which is mostly not possible so we usegroq becise its provide free tier


#  theory   #
# NLP=natural language processing --> understand and generate human language and to achieve this we need architecture and algoritms

#  Hugging face
#   The What is Hugging Face? section (26:51-33:50) introduces Hugging Face as a central AI hub—comparable to GitHub for open-source code—where developers publish, find, download, and improve AI resources (27:26-28:15).

# Core Offerings: Hugging Face hosts Models, Datasets, and Spaces (where you can try out built apps in your browser without local hardware) (28:16-28:39).
# Browsing & Filtering: The Models tab lets you search by name and filter by tasks, parameter sizes (which affect model size, resource needs, and capacity), libraries like Transformers, PyTorch, and TensorFlow, and providers (28:40-30:16).
# Model Pages & Usage: Exploring models such as Llama shows different versions, model cards, in-browser testing options, and usage guides using pipeline or AutoClasses (30:40-33:47).
