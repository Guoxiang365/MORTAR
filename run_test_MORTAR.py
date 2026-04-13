import sys, os
import time
import torch
import pandas as pd
import gc

from tqdm import tqdm

from multi_turn_test import llm_api_pipeline
from multi_turn_test import llm_pipeline
from multi_turn_test import MultiTurnConversation as mtc

# dataset
dataset_original_path = "result/ORIGINAL/ORIGINAL_with_topic_decon_{}.pkl"

datasets_paths = {
    # "P0": "OUTPUT/MORTAR/coqa_cooking/2_P0_Original_with_topic_decon_questions_q_only.pkl", 
    "P1": "OUTPUT/MORTAR/coqa_cooking/2_P1_DRS_Round_shuffle_with_topic_decon_questions_q_only.pkl", 
    "P2": "OUTPUT/MORTAR/coqa_cooking/2_P2_DRR_Round_reduction_0.3_with_topic_decon_questions_q_only.pkl", 
    "P3": "OUTPUT/MORTAR/coqa_cooking/2_P3_DRD_Round_duplication_0.3_with_topic_decon_questions_q_only.pkl", 
    "P4": "OUTPUT/MORTAR/coqa_cooking/2_P4_c12_DSR_Round_reduction_and_shuffle_0.3_with_topic_decon_questions_q_only.pkl", 
    "P5": "OUTPUT/MORTAR/coqa_cooking/2_P5_c13_DSD_Round_duplication_and_shuffle_0.3_with_topic_decon_questions_q_only.pkl", 
    "P6": "OUTPUT/MORTAR/coqa_cooking/2_P6_c23_DDR_Round_reduction_and_duplication_0.3_0.3_with_topic_decon_questions_q_only.pkl", 
    "P7": "OUTPUT/MORTAR/coqa_cooking/2_P7_c123_DDRS_Round_reduction_duplication_and_shuffle_0.3_0.3_with_topic_decon_questions_q_only.pkl"}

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

result_dir = "result/MORTAR/"
os.makedirs(result_dir, exist_ok=True)

template_system_info = "Read the following story:\n{}\nI'm going to ask you some questions about the story. Please give me concise and short answer WITHOUT explanation. Output unknown if you don't know the answer."


# for all lm pipeline
for test_lm in lm_pipelines.keys():
    obj_llm = lm_pipelines[test_lm]
    pipe, pipe_config = obj_llm.pipe_init()
    api_mode = True if "api" in test_lm else False

    # for all dataset
    for dataset_path_key in datasets_paths.keys():
        print("Processing dataset: {}, with LM: {}".format(dataset_path_key, test_lm))
        df_dataset_original_context = pd.read_pickle(dataset_original_path.format(test_lm))
        df_dataset = pd.read_pickle(datasets_paths[dataset_path_key])

        column_ds_outputs = []
        column_ds_context_history = []

        # for all dialogue in dataset
        for i in tqdm(range(len(df_dataset))):
            this_story = df_dataset.loc[i, "story"]
            this_original_questions = df_dataset.loc[i, "questions"]
            
            # start conversation
            this_conv = mtc.multi_turn_conversation_lite(f_llm_pipeline=pipe, pipeline_params=pipe_config, api_mode=api_mode)

            if test_lm != "gemma_2_9B":
                this_conv.new_rounds(
                    message_body=template_system_info.format(this_story), 
                    role="system" , 
                    send_to_lm=False)
            else:
                this_conv.new_rounds(
                    message_body=template_system_info.format(this_story), 
                    role="user" , 
                    send_to_lm=True) 

            ds_responses = []
            ds_response_dialogue_history_without_current_round = []

            # for all question in questions
            for j in range(len(this_original_questions)):
                ds_response_dialogue_history_without_current_round.append(this_conv.raw_history.copy())
                target_question = this_original_questions[j]
                try:
                    response = this_conv.new_rounds(message_body=target_question, role="user", send_to_lm=True)
                    # response = "test"
                except Exception as e:
                    print(f"Error occurred while processing question '{target_question}': {e}")
                    response = "#refuse to answer#"
                ds_responses.append(response)
            column_ds_outputs.append(ds_responses)
            column_ds_context_history.append(ds_response_dialogue_history_without_current_round)

        df_dataset["model_outputs"] = column_ds_outputs
        df_dataset["model_context_history"] = column_ds_context_history

        df_dataset["original_questions"] = df_dataset_original_context["questions"]
        df_dataset["original_questions_id"] = df_dataset_original_context["question_ids"]
        df_dataset["original_questions_decon"] = df_dataset_original_context["decon_questions"]
        df_dataset["original_model_outputs"] = df_dataset_original_context["model_outputs"]
        df_dataset["original_model_context_history"] = df_dataset_original_context["model_context_history"]

        # save df_dataset
        df_dataset.to_pickle(result_dir + "{}_{}.pkl".format(dataset_path_key, test_lm))
        df_dataset.to_json(result_dir + "{}_{}.json".format(dataset_path_key, test_lm), orient="records", lines=True)

    # cleanup
    # Explicit cleanup
    time.sleep(5)
    print("Cleaning up...")
    try:
        # Detach pipeline model from GPU first
        if 'pipe' in locals() and pipe is not None:
            model = getattr(pipe, "model", None)
            if model is not None:
                try:
                    model.to("cpu")
                except Exception as e:
                    print(f"Could not move model to CPU: {e}")
        # Break references held in the lm_pipelines dict (wrapper may hold model)
        lm_pipelines[test_lm] = None
    finally:
        # Remove local references
        for _name in ["this_conv", "pipe", "pipe_config", "obj_llm"]:
            if _name in locals():
                locals()[_name] = None
        gc.collect()
        torch.cuda.empty_cache()
    print("Cleanup done.")
    time.sleep(5)