# import os
# from dotenv import load_dotenv
# from openai import OpenAI

# load_dotenv()


# class ChatBot:
#     def __init__(self):

#         self.llm = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=os.getenv("base_url"))


#         self.messages = [
#          {
#                 "role": "system",
#              "content": "You are a helpful assistant. Your name is Ajay. Introduce yourself when asked.",
#            }
#         ]
#         self.total_tokens = 0


#     def bot(self,message):
#         global total_tokens

#         self.messages.append({"role": "user", "content": message})

#         response = self.llm.chat.completions.create(
#            model="openai/gpt-oss-20b", messages=messages
#          )

#          response_text = response.choices[0].message.content
#          self.messages.append({"role": "assistant", "content": response_text}),
#          self.total_tokens += response.usage.total_tokens
#          return response_text


#         def chat(self):
#             while True:
#                 user_input = input("Ask Something : (type q to terminate)").strip().lower()
#                 if user_input == "q":
#                     print("good luck")
#                     break

#                 bot_answer = self.bot(user_input)
#                 print(bot_answer)

#         def report(self):
#             for messsage in self.message:
#                 print(messages)

#             print(f"total consumed tokens : {total_tokens}")


# def main():
#   bot=ChatBot()
#   bot.chat()
#   bot.report()

#     # Put your program's main logic here


# # Every Python file has a built-in variable called __name__.
# #
# # - If you run this file directly (python myfile.py),
# #   Python sets __name__ to "__main__".
# #
# # - If another file imports this file (import myfile),
# #   __name__ is set to the module's name ("myfile"), not "__main__".
# #
# # So this check means: "Only run main() when this file is run directly,
# # not when it is imported by another file."
# if __name__ == "__main__":
#     main()

#     # mostly we will be using Groq provider as it free and open source. and most important to run a model in our machine we need a good hardware which is mostly not possible so we usegroq becise its provide free tier


# #  theory   #
# # NLP=natural language processing --> understand and generate human language and to achieve this we need architecture and algoritms

# #  Hugging face
# #   The What is Hugging Face? section (26:51-33:50) introduces Hugging Face as a central AI hub—comparable to GitHub for open-source code—where developers publish, find, download, and improve AI resources (27:26-28:15).

# # Core Offerings: Hugging Face hosts Models, Datasets, and Spaces (where you can try out built apps in your browser without local hardware) (28:16-28:39).
# # Browsing & Filtering: The Models tab lets you search by name and filter by tasks, parameter sizes (which affect model size, resource needs, and capacity), libraries like Transformers, PyTorch, and TensorFlow, and providers (28:40-30:16).
# # Model Pages & Usage: Exploring models such as Llama shows different versions, model cards, in-browser testing options, and usage guides using pipeline or AutoClasses (30:40-33:47).


import os
from dotenv import load_dotenv
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer

load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        )
        self.messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Your name is Ajay. Introduce yourself when asked.",
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        
        
        

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
        )

        response_text = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": response_text})

        self.total_tokens += response.usage.total_tokens
        self.input_tokens += response.usage.prompt_tokens
        self.output_tokens += response.usage.completion_tokens
        return response_text
    
    
    

    def chat(self):

        # encoding = tiktoken.get_encoding("cl100k_base")
        
        encoding=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

        while True:
            user_input = input("Ask something (type q to quit): ").strip()

            if user_input.lower() == "q":
                print("Good luck!")
                break
            if not user_input:
                continue
            # print(len(encoding.encode(user_input)))
            # print(encoding.encode(user_input))
            token_count = len(encoding.encode(user_input))
            print(token_count)
            if token_count > 10:
                print("you have exceeded token limit,try a shorter one please")
                continue
            
            if self.total_tokens>=300:
                print("unfortunately u have exceeded the  total token limit")
                break
            
            print(self.bot(user_input))
            
            
            

    def report(self):
        for msg in self.messages:
            print(f"{msg['role']}: {msg['content']}")

        print(f"Total consumed tokens: {self.total_tokens}")

        print(
            f"Total cost: ${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000:.6f}"
        )


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
