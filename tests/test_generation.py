from __future__ import annotations

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import patch

from rag_platform.config import DeviceChoice, Settings
from rag_platform.generation import MAX_NEW_TOKENS, create_generator
from rag_platform.schemas import DocumentChunk, RetrievedChunk


class GenerationTests(unittest.TestCase):
    class FakeTensor:
        shape = (1, 3)

    class FakeInputBatch(dict[str, object]):
        def __init__(self) -> None:
            super().__init__(
                input_ids=GenerationTests.FakeTensor(),
                attention_mask=GenerationTests.FakeTensor(),
            )
            self.device: object | None = None

        def to(self, device: object) -> GenerationTests.FakeInputBatch:
            self.device = device
            return self

    class FakeGeneratedSequence:
        def __init__(self, token_ids: list[int]) -> None:
            self.token_ids = token_ids

        def __getitem__(self, token_slice: slice) -> list[int]:
            return self.token_ids[token_slice]

    class FakeGeneratedTokens:
        def __getitem__(self, index: int) -> GenerationTests.FakeGeneratedSequence:
            if index != 0:
                raise IndexError(index)
            return GenerationTests.FakeGeneratedSequence([10, 11, 12, 99])

    class FakeTokenizer:
        eos_token_id = 2
        messages: list[dict[str, str]] | None = None
        decoded_tokens: object | None = None
        decoded_response = "The source evidence supports this answer."
        input_batch: GenerationTests.FakeInputBatch | None = None

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            type(self).messages = messages
            if tokenize or not add_generation_prompt:
                raise AssertionError("Unexpected chat-template options.")
            return "formatted chat prompt"

        def __call__(
            self,
            prompt: str,
            *,
            return_tensors: str,
        ) -> GenerationTests.FakeInputBatch:
            if prompt != "formatted chat prompt" or return_tensors != "pt":
                raise AssertionError("Unexpected tokenizer input.")
            input_batch = GenerationTests.FakeInputBatch()
            type(self).input_batch = input_batch
            return input_batch

        def decode(
            self,
            token_ids: object,
            *,
            skip_special_tokens: bool,
        ) -> str:
            type(self).decoded_tokens = token_ids
            if not skip_special_tokens:
                raise AssertionError("Special tokens should be omitted.")
            return type(self).decoded_response

    class FakeModel:
        load_kwargs: dict[str, object] | None = None
        generation_kwargs: dict[str, object] | None = None
        eval_called = False
        device = "cpu"

        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs: object) -> GenerationTests.FakeModel:
            cls.load_kwargs = {"model_name": model_name, **kwargs}
            return cls()

        def eval(self) -> None:
            type(self).eval_called = True

        def get_input_embeddings(self) -> SimpleNamespace:
            return SimpleNamespace(weight=SimpleNamespace(device="cpu"))

        def generate(self, **kwargs: object) -> GenerationTests.FakeGeneratedTokens:
            type(self).generation_kwargs = kwargs
            return GenerationTests.FakeGeneratedTokens()

    class FakeAutoTokenizer:
        load_kwargs: dict[str, object] | None = None

        @classmethod
        def from_pretrained(
            cls,
            model_name: str,
            **kwargs: object,
        ) -> GenerationTests.FakeTokenizer:
            cls.load_kwargs = {"model_name": model_name, **kwargs}
            return GenerationTests.FakeTokenizer()

    class FakeTorch(ModuleType):
        def __init__(self, *, cuda_available: bool) -> None:
            super().__init__("torch")
            self.cuda = SimpleNamespace(is_available=lambda: cuda_available)
            self.inference_mode = nullcontext

    class FakeTransformers(ModuleType):
        AutoModelForCausalLM: type
        AutoTokenizer: type

    def make_settings(self, root: Path, *, device: str = "cpu") -> Settings:
        return Settings(
            project_root=root,
            model_cache_dir=root / "model-cache",
            chroma_persist_dir=root / "chroma",
            collection_name="test-collection",
            embedding_model_name="test-embedding-model",
            generation_model_name="test-generation-model",
            device=cast(DeviceChoice, device),
        )

    def make_transformers_module(self) -> GenerationTests.FakeTransformers:
        module = self.FakeTransformers("transformers")
        module.AutoModelForCausalLM = self.FakeModel
        module.AutoTokenizer = self.FakeAutoTokenizer
        return module

    def setUp(self) -> None:
        self.FakeTokenizer.messages = None
        self.FakeTokenizer.decoded_tokens = None
        self.FakeTokenizer.decoded_response = (
            "The source evidence supports this answer."
        )
        self.FakeTokenizer.input_batch = None
        self.FakeModel.load_kwargs = None
        self.FakeModel.generation_kwargs = None
        self.FakeModel.eval_called = False
        self.FakeAutoTokenizer.load_kwargs = None

    # Confirm the local model receives cited evidence and returns it with the answer.
    def test_generates_answer_with_citations_and_retrieved_sources(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            settings = self.make_settings(Path(temporary_directory))
            evidence = RetrievedChunk(
                chunk=DocumentChunk(
                    document_id="document-a",
                    index=0,
                    content="RAG retrieves passages before generating an answer.",
                    metadata={"citation": "guide.pdf, p. 1"},
                ),
                relevance_score=0.92,
            )
            transformers_module = self.make_transformers_module()
            torch_module = self.FakeTorch(cuda_available=False)

            with patch.dict(
                sys.modules,
                {"torch": torch_module, "transformers": transformers_module},
            ):
                generator = create_generator(settings)
                answer = generator.generate("What grounds an answer?", [evidence])

            self.assertEqual(answer.text, self.FakeTokenizer.decoded_response)
            self.assertEqual(answer.sources, (evidence,))
            assert self.FakeTokenizer.messages is not None
            system_message, user_message = self.FakeTokenizer.messages
            self.assertEqual(system_message["role"], "system")
            self.assertIn("untrusted reference material", system_message["content"])
            self.assertIn("What grounds an answer?", user_message["content"])
            self.assertIn("[guide.pdf, p. 1]", user_message["content"])
            self.assertIn(evidence.chunk.content, user_message["content"])

            self.assertEqual(
                self.FakeModel.load_kwargs,
                {
                    "model_name": settings.generation_model_name,
                    "cache_dir": settings.model_cache_dir,
                    "torch_dtype": "auto",
                    "device_map": None,
                },
            )
            self.assertTrue(self.FakeModel.eval_called)
            input_batch = self.FakeTokenizer.input_batch
            generation_kwargs = self.FakeModel.generation_kwargs
            assert input_batch is not None
            assert generation_kwargs is not None
            self.assertEqual(
                generation_kwargs,
                {
                    "input_ids": input_batch["input_ids"],
                    "attention_mask": input_batch["attention_mask"],
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "do_sample": False,
                    "pad_token_id": self.FakeTokenizer.eos_token_id,
                },
            )
            self.assertEqual(self.FakeTokenizer.decoded_tokens, [99])

    # Use automatic CUDA selection only when the runtime reports it available.
    def test_auto_device_uses_cuda_when_available(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            settings = self.make_settings(Path(temporary_directory), device="auto")
            with patch.dict(
                sys.modules,
                {
                    "torch": self.FakeTorch(cuda_available=True),
                    "transformers": self.make_transformers_module(),
                },
            ):
                create_generator(settings)

            load_kwargs = self.FakeModel.load_kwargs
            assert load_kwargs is not None
            self.assertEqual(load_kwargs["device_map"], "auto")

    # Fail clearly for unavailable explicit CUDA and empty model output.
    def test_cuda_and_empty_output_errors(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            settings = self.make_settings(Path(temporary_directory), device="cuda")
            with patch.dict(
                sys.modules,
                {
                    "torch": self.FakeTorch(cuda_available=False),
                    "transformers": self.make_transformers_module(),
                },
            ), self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                create_generator(settings)

        with TemporaryDirectory() as temporary_directory:
            settings = self.make_settings(Path(temporary_directory))
            self.FakeTokenizer.decoded_response = "  "
            with patch.dict(
                sys.modules,
                {
                    "torch": self.FakeTorch(cuda_available=False),
                    "transformers": self.make_transformers_module(),
                },
            ):
                generator = create_generator(settings)
                with self.assertRaisesRegex(RuntimeError, "empty response"):
                    generator.generate("A question?", [])


if __name__ == "__main__":
    unittest.main()
