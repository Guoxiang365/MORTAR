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

dataset_original = "result/ORIGINAL/ORIGINAL_RESULT_{}.pkl"

dataset_ECC = {
    # "P0": "OUTPUT/MORTAR/coqa_cooking/3_P0_Original_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P1": "OUTPUT/MORTAR/coqa_cooking/3_P1_DRS_Round_shuffle_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P2": "OUTPUT/MORTAR/coqa_cooking/3_P2_DRR_Round_reduction_0.3_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P3": "OUTPUT/MORTAR/coqa_cooking/3_P3_DRD_Round_duplication_0.3_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P4": "OUTPUT/MORTAR/coqa_cooking/3_P4_c12_DSR_Round_reduction_and_shuffle_0.3_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P5": "OUTPUT/MORTAR/coqa_cooking/3_P5_c13_DSD_Round_duplication_and_shuffle_0.3_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P6": "OUTPUT/MORTAR/coqa_cooking/3_P6_c23_DDR_Round_reduction_and_duplication_0.3_0.3_with_topic_decon_questions_q_only_with_QA_check.pkl", 
    "P7": "OUTPUT/MORTAR/coqa_cooking/3_P7_c123_DDRS_Round_reduction_duplication_and_shuffle_0.3_0.3_with_topic_decon_questions_q_only_with_QA_check.pkl"}

dataset_result = "result/MORTAR/{}_{}.pkl"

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


# save embeddings

for lm_name in lm_pipelines.keys():
    for pert_key in dataset_ECC.keys():
        print(f"Processing {lm_name} on {pert_key}...")
        df_pert_llm = pd.read_pickle(dataset_result.format(pert_key, lm_name))
        column_embedding = []
        for i in tqdm(range(len(df_pert_llm))):
            this_dialogue_llm_output = df_pert_llm.loc[i,"model_outputs"]
            column_embedding.append(MORTAR_SimCalc.encoder_batch(this_dialogue_llm_output))
        df_pert_llm["model_outputs_embedding"] = column_embedding
        df_pert_llm.to_pickle(dataset_result.format(pert_key, lm_name).replace(".pkl", "_with_embedding.pkl"))
        df_pert_llm.to_json(dataset_result.format(pert_key, lm_name).replace(".pkl", "_with_embedding.json"), orient="records", lines=True)
        
# MR1 violation: ECC = True (ecc_score>1.6), a_o_similarity < 0.6
# MR2 violation: ECC = False (ecc_score>1.6), a_o_similarity > 0.6
# MR3 group: ECC= True (ecc_score<1.6), group: a_o_similarity < 0.6
# MR4 group: ECC= False (ecc_score<1.6), group: a_o_similarity > 0.6
