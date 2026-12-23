from pathlib import Path

from generation.generator import GenerationConfig, Generator
from model.checkpoint import CheckPoint
from model.constants import SPECIAL_TOKENS
from model.gpt import GPT, GPTConfig
from model.tokenizer import Tokenizer


def test_round_trip(tmp_path) -> None:
    path = Path(tmp_path) / "configuration.json"
    tokens = {token_id: name for name, token_id in SPECIAL_TOKENS.items()}
    special_len = len(SPECIAL_TOKENS)
    for key, value in enumerate("абвгдеёжзийклмнопрстуфхцчшщъыmэюя"):
        tokens[special_len + key] = value
    config = GPTConfig(
        vocab_size=len(tokens),
        embedding_dim=32,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
    )
    model = GPT.random(config)
    tokenizer = Tokenizer.load(tokens)
    CheckPoint.save(path, model, tokenizer)
    loaded_model, loaded_tokenizer = CheckPoint.load(path)
    assert loaded_model.config == model.config
    assert loaded_tokenizer.tokens == tokenizer.tokens
    generation_config = GenerationConfig(temperature=0.0)
    generator = Generator(model, tokenizer)
    loaded_generator = Generator(loaded_model, loaded_tokenizer)
    assert generator.generate("приве0", generation_config) == loaded_generator.generate(
        "приве0", generation_config
    )
