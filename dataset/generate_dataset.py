import csv
import os

INPUT_CSV = "human_texts.csv"      # 只有人类文本，label=0
OUTPUT_CSV = "human_ai_texts.csv"   # 输出混合数据集

PROMPT_TEMPLATE = """请围绕下面这段真实用户文本的内容，生成一段新的、自然的中文文本。

原始文本：
{human_text}

要求：
- 内容与原始文本主题相关
- 不要复述或逐句改写原文
- 不要出现“作为AI”“作为模型”等自我描述
- 不要出现任何来源或平台信息
- 不使用列表
- 字数控制在 100–200 字
"""

AI_LABELS = {
    "chatgpt": 1,
    "deepseek": 2,
    "gemini": 3,
    "wenxin": 4
}

def main():
    # ===== 读取人类文本 =====
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        humans = [row["text"] for row in reader]

    total = len(humans)
    print(f"📄 共读取到 {total} 条人类文本")

    # ===== 询问从第几条开始 =====
    while True:
        try:
            start_line = int(input("👉 从第几条人类文本开始？（从 1 开始）: "))
            if 1 <= start_line <= total:
                break
            else:
                print("❌ 输入超出范围")
        except ValueError:
            print("❌ 请输入数字")

    start_idx = start_line - 1  # 人类逻辑 → 程序索引

    # ===== 打开输出 CSV（追加） =====
    file_exists = os.path.exists(OUTPUT_CSV)

    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        if not file_exists:
            writer.writerow(["text", "label"])

        # ===== 主循环 =====
        for idx in range(start_idx, total):
            human_text = humans[idx]

            print("\n" + "=" * 80)
            print(f"📌 当前人类文本（第 {idx + 1} 条）")
            print(human_text)
            print("=" * 80)

            # 写入人类文本
            writer.writerow([human_text, 0])
            fout.flush()

            # 打印提问话术
            print("\n【复制下面内容 → 粘给 AI】\n")
            print(PROMPT_TEMPLATE.format(human_text=human_text))

            # 依次粘贴各 AI 的生成文本
            for ai_name, label in AI_LABELS.items():
                print(f"\n👉 当前 AI：{ai_name}（粘贴生成内容，空行结束）")

                lines = []
                while True:
                    line = input()
                    if line.strip() == "":
                        break
                    lines.append(line)

                ai_text = "\n".join(lines).strip()
                if ai_text:
                    writer.writerow([ai_text, label])
                    fout.flush()
                    print(f"✅ 已写入 {ai_name}")
                else:
                    print(f"⚠️ 跳过 {ai_name}")

            print("➡️ 下一条（Ctrl+C 可随时安全退出）")

if __name__ == "__main__":
    main()
