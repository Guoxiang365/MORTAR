import sys, os
import time
import torch
import pandas as pd
import gc

from tqdm import tqdm

from multi_turn_test import llm_api_pipeline
from multi_turn_test import llm_pipeline
from multi_turn_test import MultiTurnConversation as mtc

from MORTAR_accessory import Similarity, MORTAR_ECC_Q_Check, MORTAR_ECC_A_Check

MORTAR_SimCalc = Similarity()


datasets_paths = {
    "P0": "result/ORIGINAL/ORIGINAL_with_topic_decon_{}.pkl"
}

result_dir = "result/ORIGINAL/"

lm_pipelines = {
    # "qwen_2_0B5": llm_pipeline.qwen_2_0B5_pipeline(),
    # "qwen_2_1B5": llm_pipeline.qwen_2_1B5_pipeline(),
    # "qwen_2_7B": llm_pipeline.qwen_2_7B_pipeline(),
    # "mistral03_7B": llm_pipeline.mistral03_7B_pipeline(),
    # "llama_3_8B": llm_pipeline.llama_3_8B_pipeline(),
    # "gemma_2_9B": llm_pipeline.gemma_2_9B_pipeline(),
    # "GPT_5_nano_api": llm_api_pipeline.gpt_5_nano_api_pipeline(),
    "GPT_5_nano_high_api": llm_api_pipeline.gpt_5_nano_high_api_pipeline(),
    # "GPT_5_api": llm_api_pipeline.gpt_5_api_pipeline(),
}

all_detections = 0
all_violations = 0

for lm_name in lm_pipelines.keys():
    print("Processing LM:", lm_name)
    df_dataset = pd.read_pickle(datasets_paths["P0"].format(lm_name))
    
    embedding_answer = []
    embedding_output = []
    column_a_o_similarity=[]
    
    detections = 0
    violations = 0
    
    for i in tqdm(range(len(df_dataset))):
        this_dialogue_answers = df_dataset.iloc[i]["answers"]
        this_dialogue_outputs = df_dataset.iloc[i]["model_outputs"]
        
        answer_embeddings = MORTAR_SimCalc.encoder_batch(this_dialogue_answers)
        output_embeddings = MORTAR_SimCalc.encoder_batch(this_dialogue_outputs)

        a_o_similarity = MORTAR_SimCalc.similarity_list(answer_embeddings, output_embeddings)
        
        embedding_answer.append(answer_embeddings)
        embedding_output.append(output_embeddings)
        column_a_o_similarity.append(a_o_similarity)
        
        detections += len([sim for sim in a_o_similarity if sim is not None])
        violations += len([sim for sim in a_o_similarity if sim is not None and sim < 0.6])

    all_detections += detections
    all_violations += violations
    print(f"Total detections for {lm_name}: {detections}, violations: {violations}, violation rate: {violations/detections if detections > 0 else 0:.2%}")
    
    df_dataset["embedding_answer"] = embedding_answer
    df_dataset["embedding_output"] = embedding_output
    df_dataset["a_o_similarity"] = column_a_o_similarity
    df_dataset.to_pickle(result_dir + "ORIGINAL_RESULT_{}.pkl".format(lm_name))
    df_dataset.to_json(result_dir + "ORIGINAL_RESULT_{}.json".format(lm_name), orient="records", lines=True)
    
print(f"Overall total detections: {all_detections}, overall violations: {all_violations}, overall violation rate: {all_violations/all_detections if all_detections > 0 else 0:.2%}")