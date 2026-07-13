# evaluate.py
def calculate_accuracy(output_path, answer_path):
    with open(output_path, 'r', encoding='utf-8') as f_out, \
         open(answer_path, 'r', encoding='utf-8') as f_ans:
        output = [line.strip() for line in f_out]
        answer = [line.strip() for line in f_ans]
    
    total_chars = 0
    correct_chars = 0
    correct_sentences = 0

    for out, ans in zip(output, answer):
        if len(out) != len(ans):
            correct_sentences += 0  # 句长不同直接判错
        else:
            sentence_correct = True
            for o, a in zip(out, ans):
                total_chars += 1
                if o == a:
                    correct_chars += 1
                else:
                    sentence_correct = False
            if sentence_correct:
                correct_sentences += 1

    char_acc = correct_chars / total_chars if total_chars > 0 else 0
    sentence_acc = correct_sentences / len(answer) if len(answer) > 0 else 0
    return char_acc, sentence_acc

if __name__ == "__main__":
    char_acc, sent_acc = calculate_accuracy('data/output.txt', 'data/answer.txt')
    print(f"字准确率: {char_acc:.4f}")
    print(f"句准确率: {sent_acc:.4f}")