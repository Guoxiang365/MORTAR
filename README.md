# MORTAR: Multi-turn Metamorphic Testing for LLM-based Dialogue Systems

With the widespread application of LLM-based dialogue systems in daily life, quality assurance has become more important than ever. Recent research has successfully introduced methods to identify unexpected behaviour in single-turn testing scenarios. However, multi-turn interaction is the common real-world usage of dialogue systems, yet testing methods for such interactions remain underexplored. This is largely due to the oracle problem in multi-turn testing, which continues to pose a significant challenge for dialogue system developers and researchers. In this paper, we propose MORTAR, a metamorphic multi-turn dialogue testing approach, which mitigates the test oracle problem in testing LLM-based dialogue systems. MORTAR formalises the multi-turn testing for dialogue systems, and automates the generation of question-answer dialogue test cases with multiple dialogue-level perturbations and metamorphic relations (MRs). The automated MR matching mechanism allows MORTAR more flexibility and efficiency in metamorphic testing. The proposed approach is fully automated without reliance on LLM judges. When testing eight LLM-based dialogue systems, MORTAR reaches significantly better effectiveness with over 51\% more bugs revealed per test case when compared to the single-turn metamorphic testing baseline. Regarding the quality of bugs, MORTAR reveals higher-quality bugs in terms of diversity, precision and uniqueness. MORTAR is expected to inspire more multi-turn testing approaches, and assist developers in evaluating the dialogue system performance more comprehensively with constrained test resources and budget. 

## Implementation Details

### Dataset
CoQA: a multi-turn reading comprehension dataset with topic in multiple domains

Link: https://stanfordnlp.github.io/coqa/

### System under test
We select six open-source conversational LLMs and two representative closed-source LLMs and prompt each of them to function as a dialogue system (DS). In the prompts, the story is first provided as a reference, then the LLMs are required to answer questions with \textit{concise and short} answer to reduce unrelated information, and they are required to answer ``unknown'' if they do not know the answer. When testing these dialogue systems, we simulate a user having multi-turn dialogues with the dialogue system. We feed the dialogue system with the question sequence in each metamorphic test case along with the dialogue history, then collect the generated answer to analyse response quality.

*Table: The dialogue systems under test*

| | **Model** | **Type** | **Model Size** |
| :--- | :--- | :--- | :--- |
| DS1 | Qwen2-0.5B-Instruct | Open-source | 494M |
| DS2 | Qwen2-1.5B-Instruct | Open-source | 1.54B |
| DS3 | Qwen2-7B-Instruct | Open-source | 7.62B |
| DS4 | Mistral-7B-Instruct-v0.3 | Open-source | 7.25B |
| DS5 | Llama-3-8B-Instruct | Open-source | 8.03B |
| DS6 | Gemma-2-9b-it | Open-source | 9.24B |
| DS7 | GPT-5-nano | Closed-source (Commercial) | Unknown |
| DS8 | GPT-5 | Closed-source (Commercial) | Unknown |


## Env config

### Step 1: Create and Activate Python Environment

Create a new Conda environment with MORTAR_py39.yml:
```bash
conda env create -f MORTAR_py39.yml
conda activate MORTAR_py39
```

### Step 2: Prepare your Groq API key (free) and OpenAI api key (paid)
Groq: https://console.groq.com/

OpenAI: https://platform.openai.com/

Then put the API key in MORTAR_accessory/equivelant_context_check.py and multi_turn_test/llm_api_pipeline.py

### Step 3: Prepare CoQA dataset
Download CoQA dataset into: datasets/coqa/coqa-dev-v1.0.json

## Run MORTAR
1. Execute perturbation on original dataset
2. Run equivalent context (EC) check 
3. Collect the output of system under test
4. Use EC result to adaptively detect MR violation

Note: Step 2 and Step 3 can be paralleled. See run_all.ipynb for more details.
