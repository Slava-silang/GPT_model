import json
from dataclasses import asdict
from pathlib import Path

from .constants import VERSION
from .gpt import GPT, GPTConfig
from .tokenizer import Tokenizer


class CheckPoint:
    @staticmethod
    def load(path: Path) -> tuple[GPT, Tokenizer]:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
            try:
                config = GPTConfig(**data["config"])
                model = GPT.load(config, data["model"])
                tokenizer = Tokenizer.load(data["tokenizer"])
                return model, tokenizer
            except KeyError as error:
                raise KeyError("Incorrect GPT configuration") from error

    @staticmethod
    def save(path: Path, model: GPT, tokenizer: Tokenizer) -> None:
        config = asdict(model.config)
        tokenizer = tokenizer.save()
        model = model.save()
        with path.open("w") as file:
            json.dump(
                {
                    "config": config,
                    "model": model,
                    "tokenizer": tokenizer,
                    "version": VERSION,
                },
                file,
            )
