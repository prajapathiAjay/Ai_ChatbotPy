import dotenv
import os
from openai import OpenAI
from transformers import pipeline



dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        # insttead pf lllm we are using classifiers
        # self.llm = OpenAI(
        #           api_key=os.getenv("GROQ_API_KEY"),
        #           base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        #       )
        
        # specifing model we are going to use
        # downloaded and run model offline in our system
        self.classifier=pipeline("zero-shot-classification","typeform/distilbert-base-uncased-mnli")
        
        
        self.messages = [
                  {
                      "role": "system",
                      "content": "classify the sentiment of the text as positive,negative and neutral",
                  }
              ]

    def sentiment_analysis(self,text):
        # response=self.llm.chat.completions.create(
        #    model="openai/gpt-oss-20b",
        #    temperature=0.1,
        #    messages=[*self.messages,{'role':'user','content':text}]
        # )
        #   return response.choices[0].message.content
        labels=["sports","health","finance"]
        # result= self.classifier(text,candidate_labels=labels)
        result = self.classifier(text, candidate_labels=labels, multi_label=True)
        return result
        
        
      
    




def main():
   analyzer=Analyzer()
   sentiment=analyzer.sentiment_analysis("do exercise daily")
   print(sentiment)

if __name__=="__main__":
    main()