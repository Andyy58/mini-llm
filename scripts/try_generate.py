"""Watch the model answer one question. Run with: python scripts/try_generate.py"""

import time

from minillm.config import GenerationConfig
from minillm.generate import generate
from minillm.loader import download, load_model
from minillm.tokenizer import Tokenizer

folder = download()
model, tokenizer = load_model(folder), Tokenizer(folder)
settings = GenerationConfig.from_file(folder / "generation_config.json")

model.to("mps")

prompt = tokenizer.chat_prompt("How do I write quicksort in python?", thinking=False)

start_time = time.time()

new_ids = generate(
    model,
    tokenizer.encode(prompt),
    settings.end_ids,
    max_new_tokens=10000,
    temp=settings.temp,
    k=settings.k,
    p=settings.p,
)
for text in tokenizer.stream(new_ids):
    print(text, end="", flush=True)

print("\nTotal time: ", time.time() - start_time)
