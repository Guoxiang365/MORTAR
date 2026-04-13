# pip install openai  # SDK v1+
# pip install openai  # SDK v1+
from __future__ import annotations
from typing import Any, Dict, List, Optional, Union
import os

import openai
from openai import OpenAI

import groq
from groq import Groq



OPENAI_APIKEY = os.environ.get(
    "OPENAI_API_KEY",
    "YOUR_OPENAI_API_KEY",
)
GROQ_PAID_APIKEY = os.environ.get(
    "GROQ_API_KEY",
    "YOUR_GROQ_API_KEY",
)
GROQ_FREE_APIKEY = os.environ.get(
    "GROQ_FREE_API_KEY",
    "YOUR_GROQ_FREE_API_KEY",
)

GROQ_ORG_ID = os.environ.get("GROQ_ORG_ID", "YOUR_GROQ_ORG_ID")
OPENAI_ORG_ID = os.environ.get("OPENAI_ORG_ID", "YOUR_OPENAI_ORG_ID")

class api_pipeline():
    def __init__(self):
        super().__init__()

    def pipe_init(self) -> function:
        def pipe(messages: list) -> str:
            pass
        return pipe


class gemma_2_9B_api_pipeline(api_pipeline):
    def __init__(
        self,
        model: str = "gemma2-9b-it",
        api_key: Optional[str] = GROQ_FREE_APIKEY,
    ):
        super().__init__()
        self.client = Groq(
            api_key=api_key,
            timeout=3600.0,
        )
        self.model = model

    def pipe_init(self) -> function:
        def pipe(messages: list) -> str:
            response =  self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_completion_tokens=1024,
                top_p=0.9,
                stream=False,
                stop=None
            )
            return response.choices[0].message.content
        return pipe, None
    
class gpt_35_api_pipeline(api_pipeline):
    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        api_key: Optional[str] = OPENAI_APIKEY,
        organization: Optional[str] = OPENAI_ORG_ID,
    ):
        super().__init__()
        self.client = OpenAI(
            api_key=api_key,
            organization=organization,
            timeout=3600.0,
        )
        self.model = model

    def pipe_init(self) -> function:
        def pipe(messages: list) -> str:
            response =  self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_tokens=1024,
                top_p=0.9,
                stream=False,
                stop=None
            )
            return response.choices[0].message.content
        return pipe, None


class gpt_5_nano_api_pipeline(api_pipeline):
    def __init__(
        self,
        model: str = "gpt-5-nano",
        api_key: Optional[str] = OPENAI_APIKEY,
        organization: Optional[str] = OPENAI_ORG_ID,
        flex_mode: bool = True,
    ):
        super().__init__()
        self.client = OpenAI(
            api_key=api_key,
            organization=organization,
            timeout=3600.0,
        )
        self.model = model
        self.flex_mode = flex_mode

    def pipe_init(self) -> function:
        def pipe(messages: list) -> str:
            response =  self.client.responses.create(
                model=self.model,
                input=messages,
                text={
                    "format": {
                    "type": "text"
                    },
                    "verbosity": "low"
                },
                reasoning={"effort": "minimal"},
                service_tier="flex" if self.flex_mode else "default",
            )
            return response.output_text
        return pipe, None

class gpt_5_nano_high_api_pipeline(api_pipeline):
    def __init__(
        self,
        model: str = "gpt-5-nano",
        api_key: Optional[str] = OPENAI_APIKEY,
        organization: Optional[str] = OPENAI_ORG_ID,
        flex_mode: bool = True,
    ):
        super().__init__()
        self.client = OpenAI(
            api_key=api_key,
            organization=organization,
            timeout=3600.0,
        )
        self.model = model
        self.flex_mode = flex_mode

    def pipe_init(self) -> function:
        def pipe(messages: list) -> str:
            response =  self.client.responses.create(
                model=self.model,
                input=messages,
                text={
                    "format": {
                    "type": "text"
                    },
                    "verbosity": "low"
                },
                reasoning={"effort": "high"},
                service_tier="flex" if self.flex_mode else "default",
            )
            return response.output_text
        return pipe, None

class gpt_5_api_pipeline(api_pipeline):
    def __init__(
        self,
        model: str = "gpt-5",
        api_key: Optional[str] = OPENAI_APIKEY,
        organization: Optional[str] = OPENAI_ORG_ID,
        flex_mode: bool = True,
    ):
        super().__init__()
        self.client = OpenAI(
            api_key=api_key,
            organization=organization,
            timeout=3600.0,
        )
        self.model = model
        self.flex_mode = flex_mode

    def pipe_init(self) -> function:
        def pipe(messages: list) -> str:
            response =  self.client.responses.create(
                model=self.model,
                input=messages,
                text={
                    "format": {
                    "type": "text"
                    },
                    "verbosity": "low"
                },
                reasoning={"effort": "minimal"},
                service_tier="flex" if self.flex_mode else "default",
            )
            return response.output_text
        return pipe, None




if __name__ == "__main__":
    lm_pipelines = {
        "gemma_2_9B_api": gemma_2_9B_api_pipeline(),
        "GPT_35_api": gpt_35_api_pipeline(),
        "GPT_5_api": gpt_5_api_pipeline(),
        "GPT_5_nano_api": gpt_5_nano_api_pipeline(),
        }

    messages = [
        {"role": "user", "content": "Is 1+1=2?"},
    ]

    use_llm = "GPT_35_api"

    print(f"Testing LLM pipeline: {use_llm}")

    llm_obj = lm_pipelines[use_llm]
    pipe, _ = llm_obj.pipe_init()
    print(pipe(
        messages=messages
    ))