import json
import random
import argparse

def merge_and_shuffle_jsonl(file1_path, file2_path, output_path, seed=42, token_budget=1_000_000_000):
    """
    Mixes the Stage II selections of two domains 1:1 by training tokens and shuffles the result.
    Every sequence has the same length L, so equal token counts mean equal sequence counts.

    Args:
        file1_path (str): Stage II selected sequences of the first domain.
        file2_path (str): Stage II selected sequences of the second domain.
        output_path (str): The path to the output merged file.
        seed (int): Controls the training-data order.
        token_budget (int): Minimum total number of training tokens after mixing.
    """
    print(f"Loading data from {file1_path} and {file2_path}...")

    with open(file1_path, 'r', encoding='utf-8') as f1:
        data1 = f1.readlines()

    with open(file2_path, 'r', encoding='utf-8') as f2:
        data2 = f2.readlines()

    tokens1 = sum(len(json.loads(line)["input_ids"]) for line in data1)
    tokens2 = sum(len(json.loads(line)["input_ids"]) for line in data2)
    if tokens1 != tokens2:
        raise ValueError(f"Domain token counts must match for a 1:1 mix: {tokens1} vs {tokens2}")
    if tokens1 + tokens2 < token_budget:
        raise ValueError(f"Selected data contain {tokens1 + tokens2} tokens, below the {token_budget}-token budget")

    rng = random.Random(seed)
    rng.shuffle(data1)
    rng.shuffle(data2)

    print("Merging and shuffling the selected data...")
    merged_data = data1 + data2
    rng.shuffle(merged_data)
    print(f"Writing {len(merged_data)} sequences to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f_out:
        f_out.writelines(merged_data)

    print("--- Merging and shuffling process completed successfully! ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按 1:1 token 比例混合两个领域的数据。")
    parser.add_argument("--input_file1", type=str, required=True, help="输入的JSONL文件路径。")
    parser.add_argument("--input_file2", type=str, required=True, help="输入的JSONL文件路径。")
    parser.add_argument("--output_file", type=str, required=True, help="输出的JSONL文件路径。")
    parser.add_argument("--seed", type=int, default=42, help="随机种子。")
    parser.add_argument("--token_budget", type=int, default=1_000_000_000, help="两个领域混合后至少包含的训练 token 数。")

    args = parser.parse_args()
    merge_and_shuffle_jsonl(args.input_file1, args.input_file2, args.output_file,
                           seed=args.seed, token_budget=args.token_budget)
