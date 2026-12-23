from pathlib import Path

from generation.generator import GenerationConfig, Generator
from model.gpt import GPT, GPTConfig
from model.tokenizer import Tokenizer
from training.parser import VocabularyBuilder


def __main__():
    path = Path(__file__).resolve().parent.parent / "file.txt"
    vocab = VocabularyBuilder(300).build_vocabulary([path])
    config = GPTConfig(
        embedding_dim=64,
        vocab_size=len(vocab),
        hidden_dim=96,
        num_heads=4,
        num_layers=3,
    )
    tokenizer = Tokenizer.load(vocab)
    model = GPT.random(config)
    generator = Generator(model, tokenizer)
    generation_config = GenerationConfig(
        max_new_tokens=10,
        temperature=2.0,
        top_p=0.8,
        top_k=50,
    )
    print("start")
    memory = ""
    while True:
        prompt = input()
        answer = generator.generate(memory + prompt, generation_config)
        print(answer)
        memory += prompt + answer


if __name__ == "__main__":
    __main__()
