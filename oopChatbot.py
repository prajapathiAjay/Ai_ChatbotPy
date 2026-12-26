import os
from dotenv import load_dotenv
from openai import OpenAI
import tiktoken
import time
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
        # self iteration for summarizing data in context window

        self.iteration=0

    def trim_messages(self, max_number=4):
        # sliding window approach

        if len(self.messages) < max_number:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        trimmed_messages = other_messages[-max_number:]

        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages, las_tMessages = (other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely,keeping key facts and decision",
                },
                *early_messages,
            ],
        )
        
        self.summarized_messages={
            "role":"system",
            "content":f'''this is the summary of five early messages :{response.choices[0].message.content}'''
        }
        self.messages=[*system_messages,self.summarized_messages,*las_tMessages]
        print("summarization is successfull")
        
        
    def bot(self, message):
        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b", messages=self.messages, stream=True
        )

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    # we use flush to true becuase python may saome time buffer the output instead of displaying immediately we want the chuck to dispaly immediately as its generated
                    print(delta, end="", flush=True)
                    response_text += delta
                    # time.sleep(0.50)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
               

        print()
        # self.trim_messages();
        self.summarize_messages()
        self.messages.append({"role": "assistant", "content": response_text})
        print(self.messages)
        return response_text

        # =========== for by default streaf=False
        # response_text = response.choices[0].message.content
        # self.messages.append({"role": "assistant", "content": response_text})

        # self.total_tokens += response.usage.total_tokens
        # self.input_tokens += response.usage.prompt_tokens
        # self.output_tokens += response.usage.completion_tokens
        # return response_text

    def chat(self):

        # encoding = tiktoken.get_encoding("cl100k_base")

        encoding = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

        while True:
            self.iteration += 1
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
            # if token_count > 10:
            #     print("you have exceeded token limit,try a shorter one please")
            #     continue

            # if self.total_tokens>=300:
            #     print("unfortunately u have exceeded the  total token limit")
            #     break

            # print(self.bot(user_input))
            self.bot(user_input)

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
