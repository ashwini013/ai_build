import os
from getpass import getpass

from openai import OpenAI

OPEN_API_KEY = getpass("Enter your OpenAI API key: ")

os.environ["OPENAI_API_KEY"] = OPEN_API_KEY

client = OpenAI()

MODEL = "gpt-5.5"

response = client.responses.create(
    model=MODEL,
    instructions="You are a helpful assistant. Answer in one sentence",
    input="What is a large language mode"
)

print(response.output_text)
