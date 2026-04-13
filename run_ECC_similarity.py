import pandas as pd
import os
import json
from tqdm import tqdm
import time
from MORTAR_accessory import Similarity, MORTAR_ECC_Q_Check, MORTAR_ECC_A_Check

SimCalc = Similarity()
Q_checker = MORTAR_ECC_Q_Check()
A_checker = MORTAR_ECC_A_Check(mode="paid")

file_paths_2 = {
    "0.3": {
        "P0": "OUTPUT/MORTAR/coqa_cooking/2_P0_Original_with_topic_decon_questions_q_only.pkl",
        "P1": "OUTPUT/MORTAR/coqa_cooking/2_P1_DRS_Round_shuffle_with_topic_decon_questions_q_only.pkl",
        "P2": "OUTPUT/MORTAR/coqa_cooking/2_P2_DRR_Round_reduction_0.3_with_topic_decon_questions_q_only.pkl",
        "P3": "OUTPUT/MORTAR/coqa_cooking/2_P3_DRD_Round_duplication_0.3_with_topic_decon_questions_q_only.pkl",
        "P4": "OUTPUT/MORTAR/coqa_cooking/2_P4_c12_DSR_Round_reduction_and_shuffle_0.3_with_topic_decon_questions_q_only.pkl",
        "P5": "OUTPUT/MORTAR/coqa_cooking/2_P5_c13_DSD_Round_duplication_and_shuffle_0.3_with_topic_decon_questions_q_only.pkl",
        "P6": "OUTPUT/MORTAR/coqa_cooking/2_P6_c23_DDR_Round_reduction_and_duplication_0.3_0.3_with_topic_decon_questions_q_only.pkl",
        "P7": "OUTPUT/MORTAR/coqa_cooking/2_P7_c123_DDRS_Round_reduction_duplication_and_shuffle_0.3_0.3_with_topic_decon_questions_q_only.pkl"
    },
    "0.1": {
        "P0": "OUTPUT/MORTAR/coqa_cooking/2_P0_Original_with_topic_decon_questions_q_only.pkl",
        "P1": "OUTPUT/MORTAR/coqa_cooking/2_P1_DRS_Round_shuffle_with_topic_decon_questions_q_only.pkl",
        "P2": "OUTPUT/MORTAR/coqa_cooking/2_P2_DRR_Round_reduction_0.1_with_topic_decon_questions_q_only.pkl",
        "P3": "OUTPUT/MORTAR/coqa_cooking/2_P3_DRD_Round_duplication_0.1_with_topic_decon_questions_q_only.pkl",
        "P4": "OUTPUT/MORTAR/coqa_cooking/2_P4_c12_DSR_Round_reduction_and_shuffle_0.1_with_topic_decon_questions_q_only.pkl",
        "P5": "OUTPUT/MORTAR/coqa_cooking/2_P5_c13_DSD_Round_duplication_and_shuffle_0.1_with_topic_decon_questions_q_only.pkl",
        "P6": "OUTPUT/MORTAR/coqa_cooking/2_P6_c23_DDR_Round_reduction_and_duplication_0.1_0.1_with_topic_decon_questions_q_only.pkl",
        "P7": "OUTPUT/MORTAR/coqa_cooking/2_P7_c123_DDRS_Round_reduction_duplication_and_shuffle_0.1_0.1_with_topic_decon_questions_q_only.pkl"
    },
    "0.5": {
        "P0": "OUTPUT/MORTAR/coqa_cooking/2_P0_Original_with_topic_decon_questions_q_only.pkl",
        "P1": "OUTPUT/MORTAR/coqa_cooking/2_P1_DRS_Round_shuffle_with_topic_decon_questions_q_only.pkl",
        "P2": "OUTPUT/MORTAR/coqa_cooking/2_P2_DRR_Round_reduction_0.5_with_topic_decon_questions_q_only.pkl",
        "P3": "OUTPUT/MORTAR/coqa_cooking/2_P3_DRD_Round_duplication_0.5_with_topic_decon_questions_q_only.pkl",
        "P4": "OUTPUT/MORTAR/coqa_cooking/2_P4_c12_DSR_Round_reduction_and_shuffle_0.5_with_topic_decon_questions_q_only.pkl",
        "P5": "OUTPUT/MORTAR/coqa_cooking/2_P5_c13_DSD_Round_duplication_and_shuffle_0.5_with_topic_decon_questions_q_only.pkl",
        "P6": "OUTPUT/MORTAR/coqa_cooking/2_P6_c23_DDR_Round_reduction_and_duplication_0.5_0.5_with_topic_decon_questions_q_only.pkl",
        "P7": "OUTPUT/MORTAR/coqa_cooking/2_P7_c123_DDRS_Round_reduction_duplication_and_shuffle_0.5_0.5_with_topic_decon_questions_q_only.pkl"
    }
}

# run_thre_keys = ['0.1', '0.3', '0.5']

run_thre_keys = ['0.1', '0.5']
run_pert_keys = ['P2','P3','P4','P5','P6','P7']

file_paths_3={}

TEST_MODE = False

################ Process original ################

# thre = '0.3'
# pert_key = "P0"

# df_dataset_original = pd.read_pickle(file_paths_2[thre][pert_key])
# file_paths_3[thre] = {}
    
# Column_Decon_original_q_answer_list = []

# for i in tqdm(range(len(df_dataset_original))):
#     # get ans of decon original q
#     this_article = df_dataset_original.loc[i, "story"]
#     original_questions_decon = df_dataset_original.loc[i, "decon_questions"]

#     answers_original_q_decon = []
#     for decon_original_question in original_questions_decon:
#         if "#unclear#" in decon_original_question.lower():
#             answer_original_q_decon = "Unknown."
#         else:
#             answer_original_q_decon = A_checker.get_answer_of_decon_question(article = this_article, decon_question = decon_original_question)
#         # answer_original_q_decon = "TEST"
#         answers_original_q_decon.append(answer_original_q_decon)
#     Column_Decon_original_q_answer_list.append(answers_original_q_decon)
#     time.sleep(0.01)

# df_dataset_original["Decon_original_q_answer"] = Column_Decon_original_q_answer_list

# df_dataset_original.to_pickle(file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_"))
# df_dataset_original.to_csv(file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.csv").replace("/2_", "/3_"))
# df_dataset_original.to_json(file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.json").replace("/2_", "/3_"), orient="records", lines=True)
# file_paths_3[thre][pert_key] = file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_")
# {"0.3": {"P0": "OUTPUT/MORTAR/coqa_cooking/3_P0_Original_with_topic_decon_questions_q_only_with_QA_check.pkl"}}
################ Process perturbed ################

for thre in run_thre_keys:
    df_dataset_original = pd.read_pickle(file_paths_2[thre]["P0"].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_"))
    file_paths_3[thre] = {}
    file_paths_3[thre]["P0"] = file_paths_2[thre]["P0"].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_")
    file_paths_3[thre]["P1"] = file_paths_2[thre]["P0"].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_")
    
    for pert_key in run_pert_keys:
        print(f"Loading perturbed dataset with R&R threshold {thre} and perturbation {pert_key}...")

        df_dataset_pert = pd.read_pickle(file_paths_2[thre][pert_key])

        Column_Q_similarity_list = []
        # Column_Decon_original_q_answer_list = []
        Column_Decon_pert_q_answer_list = []
        Column_A_similarity_list = []
        Column_ECC_Score = []

        for i in tqdm(range(len(df_dataset_pert))):
            # Q sim
            original_questions = df_dataset_original.loc[i, "questions"]
            original_question_ids = df_dataset_original.loc[i, "question_ids"]
            original_questions_decon = df_dataset_original.loc[i, "decon_questions"]
            original_decon_q_answers = df_dataset_original.loc[i, "Decon_original_q_answer"]
            dict_original_question_ids =  dict(zip(original_question_ids, original_questions))
            dict_original_decon_q_ids = dict(zip(original_question_ids, original_questions_decon))
            dict_original_decon_q_answer_ids = dict(zip(original_question_ids, original_decon_q_answers))
        
            pert_questions = df_dataset_pert.loc[i, "questions"]
            pert_questions_decon = df_dataset_pert.loc[i, "decon_questions"]
            pert_questions_original_question_ids = df_dataset_pert.loc[i, "question_ids"]
            corresponding_original_questions_decon = [dict_original_decon_q_ids[qid] for qid in pert_questions_original_question_ids]

            similarity_pert_q_decon = Q_checker.semantic_similarity_two_lists(pert_questions_decon, corresponding_original_questions_decon)
            Column_Q_similarity_list.append(similarity_pert_q_decon)

            # A sim
            this_article = df_dataset_original.loc[i, "story"]
            answers_pert_q_decon = []
            for decon_pert_question in pert_questions_decon:
                if "#unclear#" in decon_pert_question.lower():
                    answer_pert_q_decon = "Unknown."
                else:
                    answer_pert_q_decon = A_checker.get_answer_of_decon_question(article = this_article, decon_question = decon_pert_question)
                # answer_pert_q_decon = "TEST"
                answers_pert_q_decon.append(answer_pert_q_decon)
            corresponding_original_decon_q_answers = [dict_original_decon_q_answer_ids[qid] for qid in pert_questions_original_question_ids]
            Column_Decon_pert_q_answer_list.append(corresponding_original_decon_q_answers)

            list_decon_answers = SimCalc.semantic_similarity_two_lists(answers_pert_q_decon, corresponding_original_decon_q_answers)
            Column_A_similarity_list.append(list_decon_answers)
            Column_ECC_Score.append([a+b for a, b in zip(similarity_pert_q_decon, list_decon_answers)])

        df_dataset_pert["Decon_q_similarity"] = Column_Q_similarity_list
        df_dataset_pert["Decon_original_q_answer"] = df_dataset_original["Decon_original_q_answer"]
        df_dataset_pert["Decon_pert_q_answer"] = Column_Decon_pert_q_answer_list
        df_dataset_pert["Decon_a_similarity"] = Column_A_similarity_list

        df_dataset_pert["ECC_score"] = Column_ECC_Score

        df_dataset_pert.to_pickle(file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_"))
        df_dataset_pert.to_csv(file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.csv").replace("/2_", "/3_"))
        df_dataset_pert.to_json(file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.json").replace("/2_", "/3_"), orient="records", lines=True)
        file_paths_3[thre][pert_key] = file_paths_2[thre][pert_key].replace(".pkl", "_with_QA_check.pkl").replace("/2_", "/3_")

with open(os.path.join("OUTPUT/MORTAR/coqa_cooking/", "file_paths_3.json"), "w") as f:
    json.dump(file_paths_3, f)
