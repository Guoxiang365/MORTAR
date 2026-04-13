import random
import pandas as pd

class Perturbations():
    def __init__(self, random_seed=42, reduction_ratio=0.3, duplication_ratio=0.3):
        self.RANDOM_SEED = random_seed
        random.seed(self.RANDOM_SEED)
        self.REDUCTION_RATIO = reduction_ratio
        self.DUPLICATION_RATIO = duplication_ratio

    def P1_DRS_Round_shuffle(self,test_case: pd.Series):
        random.seed(self.RANDOM_SEED)
        story = test_case['story']
        questions = test_case['questions']
        answers = test_case['answers']
        total_rounds_num = test_case['total_rounds_num']
        
        round_indices = list(range(total_rounds_num))
        random.shuffle(round_indices)
        
        shuffled_questions = [questions[i] for i in round_indices]
        shuffled_answers = [answers[i] for i in round_indices]
        shuffled_question_ids = [test_case['question_ids'][i] for i in round_indices]
        
        return pd.Series({
            "id": test_case['id'],
            "story": story,
            "questions": shuffled_questions,
            "question_ids": shuffled_question_ids,
            "answers": shuffled_answers,
            "total_rounds_num": total_rounds_num
        })

    def P2_DRR_Round_reduction(self, test_case: pd.Series):
        random.seed(self.RANDOM_SEED)
        story = test_case['story']
        questions = test_case['questions']
        answers = test_case['answers']
        total_rounds_num = test_case['total_rounds_num']

        num_to_keep = max(1, int(total_rounds_num * (1 - self.REDUCTION_RATIO)))
        selected_indices = sorted(random.sample(range(total_rounds_num), num_to_keep))
        
        reduced_questions = [questions[i] for i in selected_indices]
        reduced_answers = [answers[i] for i in selected_indices]
        reduced_question_ids = [test_case['question_ids'][i] for i in selected_indices]
        
        return pd.Series({
            "id": test_case['id'],
            "story": story,
            "questions": reduced_questions,
            "question_ids": reduced_question_ids,
            "answers": reduced_answers,
            "total_rounds_num": len(reduced_questions),
        })

    def P3_DRD_Round_duplication(self, test_case: pd.Series):
        random.seed(self.RANDOM_SEED)
        story = test_case['story']
        questions = test_case['questions']
        answers = test_case['answers']
        total_rounds_num = test_case['total_rounds_num']
        
        num_to_duplicate = max(1, int(total_rounds_num * self.DUPLICATION_RATIO))
        indices_to_duplicate = random.sample(range(total_rounds_num), num_to_duplicate)
        
        duplicated_questions = questions[:]
        duplicated_answers = answers[:]
        duplicated_question_ids = test_case['question_ids'][:]

        for idx in indices_to_duplicate:
            insert_position = random.randint(0, len(duplicated_questions))
            duplicated_questions.insert(insert_position, questions[idx])
            duplicated_answers.insert(insert_position, answers[idx])
            duplicated_question_ids.insert(insert_position, test_case['question_ids'][idx])

        return pd.Series({
            "id": test_case['id'],
            "story": story,
            "questions": duplicated_questions,
            "question_ids": duplicated_question_ids,
            "answers": duplicated_answers,
            "total_rounds_num": len(duplicated_questions),
        })

    def P4_c12_DSR_Round_reduction_and_shuffle(self, test_case: pd.Series):
        reduced_case = self.P2_DRR_Round_reduction(test_case)
        shuffled_case = self.P1_DRS_Round_shuffle(reduced_case)
        return shuffled_case

    def P5_c13_DSD_Round_duplication_and_shuffle(self, test_case: pd.Series):
        duplicated_case = self.P3_DRD_Round_duplication(test_case)
        shuffled_case = self.P1_DRS_Round_shuffle(duplicated_case)
        return shuffled_case

    def P6_c23_DDR_Round_reduction_and_duplication(self, test_case: pd.Series):
        reduced_case = self.P2_DRR_Round_reduction(test_case)
        duplicated_case = self.P3_DRD_Round_duplication(reduced_case)
        return duplicated_case

    def P7_c123_DDRS_Round_reduction_duplication_and_shuffle(self, test_case: pd.Series):
        reduced_case = self.P2_DRR_Round_reduction(test_case)
        duplicated_case = self.P3_DRD_Round_duplication(reduced_case)
        shuffled_case = self.P1_DRS_Round_shuffle(duplicated_case)
        return shuffled_case