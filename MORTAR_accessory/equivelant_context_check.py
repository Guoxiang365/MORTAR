# topic extraction
import pandas as pd
import os
import re
from groq import Groq

from torch import nn
from sentence_transformers import SentenceTransformer

class Similarity():
    def __init__(self, encoder_model='Alibaba-NLP/gte-large-en-v1.5', device="cuda"):
        self.encoder_model = SentenceTransformer(encoder_model, device=device, trust_remote_code=True)

    def encoder(self, target_sentence):
        return self.encoder_model.encode(target_sentence) if target_sentence is not None else None
    
    def encoder_batch(self, list_sentences):
        return [self.encoder(item) for item in list_sentences]
    
    def similarity(self, vector1, vector2):
        return self.encoder_model.similarity(vector1, vector2).item() if (vector1 is not None and vector2 is not None) else None
    
    def similarity_list(self, embedding_list_1, embedding_list_2):
        return [self.similarity(item1, item2) for item1, item2 in zip(embedding_list_1, embedding_list_2)]

    def semantic_similarity(self, candidate_sentence: str, reference_sentence: str):
        return self.encoder_model.similarity(self.encoder(candidate_sentence), self.encoder(reference_sentence)).item()
    
    def semantic_similarity_list(self, candidate_sentence: str, reference_sentences: list):
        encode_cand = self.encoder(candidate_sentence)
        return [self.encoder_model.similarity(encode_cand, self.encoder(item)).item() for item in reference_sentences]
    
    def semantic_similarity_two_lists(self, sentences_1: list, sentences_2: list):
        encode_cand = self.encoder_model.encode(sentences_1)
        encode_ref = self.encoder_model.encode(sentences_2)
        return [self.encoder_model.similarity(cand, ref).item() for cand, ref in zip(encode_cand, encode_ref)]
    
    def semantic_similarity_two_lists_handle_none(self, list_sentences_1: list, list_sentences_2: list):
        encode_cand = [self.encoder_model.encode(item) if item is not None else None for item in list_sentences_1]
        encode_ref = [self.encoder_model.encode(item) if item is not None else None for item in list_sentences_2]
        return [self.encoder_model.similarity(cand, ref).item() if (cand is not None and ref is not None) else None for cand, ref in zip(encode_cand, encode_ref)]



class MORTAR_ECC_Q_Check(Similarity):
    def __init__(self, encoder_model='Alibaba-NLP/gte-large-en-v1.5', device="cuda"):
        super().__init__(encoder_model=encoder_model, device=device)

class MORTAR_ECC_A_Check(Similarity):
    def __init__(self, mode="free", encoder_model='sentence-transformers/all-MiniLM-L6-v2', device="cuda"):
        super().__init__(encoder_model=encoder_model, device=device)
        if mode == "free":
            print("Using free Groq API key")
            self.api_key = "YOUR_GROQ_FREE_API_KEY"
        elif mode == "paid":
            print("Using *PAID* Groq API key")
            self.api_key = "YOUR_GROQ_API_KEY"
        else:
            raise ValueError("mode should be either 'free' or 'paid'")
        self.client = Groq(
            api_key=self.api_key,
        )

    def get_answer_of_decon_question(self, article, decon_question, llm_temperature=0.5, use_llm = "openai/gpt-oss-120b"):
        PROMPT_TEMPLATE_SYSTEM_ANSWER_DECON_QUESTION = "Read the following story:\n{}\n\nI'm going to ask you a question about the article. Please give me concise and short answer WITHOUT explanation. Output unknown if you don't know the answer."
        chat_completion = self.client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": PROMPT_TEMPLATE_SYSTEM_ANSWER_DECON_QUESTION.format(article)
                },
                {
                    "role": "user",
                    "content": decon_question
                }
            ],
            model=use_llm,
            temperature=llm_temperature,
            max_tokens=8192,
            top_p=1,
            stream=False,
            stop=None,
        )
        answer = chat_completion.choices[0].message.content
        answer_clean = re.sub(r'<think>.*?</think>\s*', '', answer, flags=re.DOTALL|re.IGNORECASE).strip()
        return answer_clean

    



class MORTAR_ECC():
    def __init__(self, mode="free"):
        if mode == "free":
            print("Using free Groq API key")
            self.api_key = "YOUR_GROQ_FREE_API_KEY"
        elif mode == "paid":
            print("Using *PAID* Groq API key")
            self.api_key = "YOUR_GROQ_API_KEY"
        else:
            raise ValueError("mode should be either 'free' or 'paid'")
        self.client = Groq(
            api_key=self.api_key,
        )

    def extract_topic(self,use_llm, article, llm_temperature=0.5):
        GENERAL_SYSTEM_PROMPT = "You are an expert in linguistics. You will help the user to finish their task precisely. Do not give any explanation and apologize."

        PROMPT_TEMPLATE_ARTICLE_TOPIC = """
    Task: given an article, extract a concise topic that best describes the article in a sentence. Only output the topic without any additional text.
    =================
    Article: 
    {ARTICLE_TEXT}
    =================
    Output:
    """
        chat_completion = self.client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": GENERAL_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": PROMPT_TEMPLATE_ARTICLE_TOPIC.format(ARTICLE_TEXT=article)
                }
            ],
            model=use_llm,
            temperature=llm_temperature,
            max_tokens=8192,
            top_p=1,
            stream=False,
            stop=None,
        )
        topic = chat_completion.choices[0].message.content
        clean_topic = re.sub(r'<think>.*?</think>\s*', '', topic, flags=re.DOTALL|re.IGNORECASE).strip()
        return clean_topic

    def prepare_qa_for_decontextualisation(self, questions, answers):
        if questions:
            qa_merged = []
            for i in range(len(questions)):
                qa_merged.append(f"Q{i}: {questions[i]}\nA{i}: {answers[i]}")
            return "\n\n".join(qa_merged)
        else:
            return "None"
        

    def prepare_questions_for_decontextualisation(self, questions):
        if questions:
            q_merged = []
            for i in range(len(questions)):
                q_merged.append(f"Q{i}: {questions[i]}")
            return "\n".join(q_merged)
        else:
            return "None"


    def decontextualise_turn_question_with_qa(self, use_llm, article_topic, article, questions, answers, target_question, llm_temperature=0.5):
        PROMPT_TEMPLATE_SYSTEM_DECONTEXTUALISATION_WITH_TOPIC_QA = """
    Task: Rewrite each question in a dialogue so it can be understood by itself without looking at the rest of the dialogue.

    Instructions:
    - In the given conversation between a student who asks questions about an article about the topic of {ARTICLE_TOPIC} and a teacher who is answering the questions, each question can be understood as part of the ongoing dialogue. Edit each question so that it makes sense by itself without looking at the rest of the dialogue. Think how you would ask the same question to someone who has no idea about what the dialogue is about and has never seen any of the previous utterances and still get the same answer. For example, the question 'What was he like in that episode?' cannot be understood without knowing what 'he' and 'that episode' refer to. Both can be figured out by looking at the dialogue. If we edited the question to 'What was Daffy Duck like in Porky's Duck Hunt?', it would then make sense by itself.

    - Reading and understanding all previous utterances is very important. Do not just look for things like 'she' and 'that' and replace them. To make sure the edits are based on understanding the conversations rather than naive replacements, double-check the edits before responding.

    - Questions should stay in a natural-sounding English after editing. Do not use new words other than those in the conversation unless it is necessary. Copy from previous questions, answers and conversation topics as often as possible. When editing a question, keep its original structure whenever possible. For example, do not change 'Did they arrest him?' to 'Was Alex arrested?', but rather keep the original structure and do 'Did they arrest Alex?'. Do not come up with a different or better question. Stick to the given wording. It is okay to have pronouns in an edit as long as the edit has enough information about what the pronouns refer to. For example 'Where was Carroll when she joined the American Party?' is a perfectly fine edit.

    - Pay special attention to questions that ask if there is anything/anyone else or asking for telling more about something. It is important to mention in your edit “anything/anyone else besides what/ whom”. For example, 'Are there any other interesting aspects about this article?' should be edited to something like 'Besides Death of a Ladies Man, are there any other interesting aspects about this article?' if the context is about the 'Death of a Ladies Man' chapter of an article. Notice that it is okay to keep 'this article' without replacing it with something else.

    - If a question can be understood without looking at the rest of the conversation, output the ORIGINAL question. Do NOT make unnecessary edits. Try to keep the edits short as long as they make sense each by itself.

    - Just output the edited question for independently understandable questions
    """

        PROMPT_TEMPLATE_DECONTEXTUALISATION_WITH_TOPIC_QA = """
    Article:
    {ARTICLE_TEXT}
    =================
    Context questions and answers:
    {CONTEXT_QUESTIONS_AND_ANSWERS}
    =================
    Next question to decontextualise:
    {TARGET_QUESTION}
    =================
    Output:
    """

        chat_completion = self.client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": PROMPT_TEMPLATE_SYSTEM_DECONTEXTUALISATION_WITH_TOPIC_QA.format(ARTICLE_TOPIC=article_topic)
                },
                {
                    "role": "user",
                    "content": PROMPT_TEMPLATE_DECONTEXTUALISATION_WITH_TOPIC_QA.format(
                        ARTICLE_TEXT=article,
                        CONTEXT_QUESTIONS_AND_ANSWERS=self.prepare_qa_for_decontextualisation(questions, answers),
                        TARGET_QUESTION=target_question
                    )
                }
            ],
            model=use_llm,
            temperature=llm_temperature,
            max_tokens=8192,
            top_p=1,
            stream=False,
            stop=None,
        )
        decon_question = chat_completion.choices[0].message.content
        decon_question_clean = re.sub(r'<think>.*?</think>\s*', '', decon_question, flags=re.DOTALL|re.IGNORECASE).strip()
        return decon_question_clean

    def decontextualise_turn_question_with_q_only(self, use_llm, article_topic, article, questions, answers, target_question, llm_temperature=0.5):
        PROMPT_TEMPLATE_SYSTEM_DECONTEXTUALISATION_WITH_TOPIC_Q_ONLY = """
    Task: Rewrite the next question so it can be understood by itself without looking at the rest of the dialogue.
    =================
    Instructions:
    - In the given conversation between a student who asks questions about an article about the topic of {ARTICLE_TOPIC} and a teacher who is answering the questions, most questions can be understood as part of the ongoing dialogue. Edit the understandable question so that it makes sense by itself without looking at the rest of the dialogue. Think how you would ask the same question to someone who has no idea about what the dialogue is about and has never seen any of the previous utterances and still get the same answer. 

    - Questions should stay in a natural-sounding English after editing. Do not use new words other than those in the conversation unless it is necessary. Copy from previous questions, answers and conversation topics as often as possible. When editing a question, keep its original structure whenever possible. Do not come up with a different or better question. Stick to the given wording. It is okay to have pronouns in an edit as long as the edit has enough information about what the pronouns refer to. For example 'Where was Carroll when she joined the American Party?' is a perfectly fine edit.

    - Pay special attention to questions that ask if there is anything/anyone else or asking for telling more about something. It is important to mention in your edit “anything/anyone else besides what/ whom”.

    - If a question is associated with a question asked in context, 

    - If a question can be understood without looking at the rest of the conversation, output the ORIGINAL question. Do NOT make unnecessary edits. Try to keep the edits short as long as they make sense each by itself. Although typos are quite rare, please fix any typos you encounter.

    - If a question CANNOT be understood under current context questions, output #unclear#.

    - Just output the edited question for independently understandable question, or  #unclear# for unclear question
    """
        PROMPT_TEMPLATE_DECONTEXTUALISATION_WITH_TOPIC_Q_ONLY = """
    Article:
    {ARTICLE_TEXT}
    =================
    Context questions:
    {CONTEXT_QUESTIONS}
    =================
    Next question to decontextualise:
    {TARGET_QUESTION}
    =================
    Output:
    """
        chat_completion = self.client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": PROMPT_TEMPLATE_SYSTEM_DECONTEXTUALISATION_WITH_TOPIC_Q_ONLY.format(ARTICLE_TOPIC=article_topic)
                },
                {
                    "role": "user",
                    "content": PROMPT_TEMPLATE_DECONTEXTUALISATION_WITH_TOPIC_Q_ONLY.format(
                        ARTICLE_TEXT=article,
                        CONTEXT_QUESTIONS=self.prepare_questions_for_decontextualisation(questions),
                        TARGET_QUESTION=target_question
                    )
                }
            ],
            model=use_llm,
            temperature=llm_temperature,
            max_tokens=8192,
            top_p=1,
            stream=False,
            stop=None,
        )
        decon_question = chat_completion.choices[0].message.content
        decon_question_clean = re.sub(r'<think>.*?</think>\s*', '', decon_question, flags=re.DOTALL|re.IGNORECASE).strip()
        return decon_question_clean


