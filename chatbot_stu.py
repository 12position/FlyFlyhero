import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer
import os

# ================= 配置路径 =================
model_path = os.path.join("onnx_output", "qwen3_int8.onnx")
# 注意：这里依然指向本地的 Qwen3 文件夹
tokenizer_path = "Qwen3-1.7B"

# 检查模型
if not os.path.exists(model_path):
    print(f"❌ 未找到模型文件: {model_path}")
    exit(1)

print(f"--- Loading Model: {model_path} ---")
sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

print(f"--- Loading Tokenizer: {tokenizer_path} ---")
try:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
except Exception as e:
    print(f"❌ Tokenizer 加载失败: {e}")
    exit(1)

# ================= TODO 6: 实现自回归生成循环 (定长修复版) =================
def generate(prompt, max_tokens=50):
    # 1. 预处理 Prompt
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(text, return_tensors="np")
    input_ids = inputs["input_ids"].astype(np.int64)
    
    # 获取模型输入名 (防御性编程)
    model_input_names = [x.name for x in sess.get_inputs()]
    
    print(f"Qwen: ", end="", flush=True)
    
    # 【关键设置】模型被锁死在 32 长度，我们必须遵守这个规则
    FIXED_SEQ_LEN = 32
    
    for _ in range(max_tokens):
        # 获取当前真实数据的长度
        current_len = input_ids.shape[1]
        
        # 如果长度超过 32，模型就处理不了了，强制停止
        if current_len >= FIXED_SEQ_LEN:
            print(" [达到模型长度限制 32]")
            break
            
        # =====================================================
        # [核心修复 1] 构造 Padding
        # 我们创建一个全为 0 的长度为 32 的 buffer
        # =====================================================
        padded_input_ids = np.zeros((1, FIXED_SEQ_LEN), dtype=np.int64)
        # 把真实数据填入 buffer 的前半部分
        padded_input_ids[0, :current_len] = input_ids[0, :]
        
        ort_inputs = {
            "input_ids": padded_input_ids
        }
        
        # 如果模型还需要 attention_mask，我们也对应构造一个补齐的 mask
        if "attention_mask" in model_input_names:
            padded_mask = np.zeros((1, FIXED_SEQ_LEN), dtype=np.int64)
            padded_mask[0, :current_len] = 1 # 真实部分是1
            # padding 部分保持 0
            ort_inputs["attention_mask"] = padded_mask
        
        # 2. 执行推理
        try:
            outputs = sess.run(None, ort_inputs)
        except Exception as e:
            print(f"\n[推理错误] {e}")
            break

        logits = outputs[0] # Shape: (1, 32, vocab_size)
        
        # =====================================================
        # [核心修复 2] 提取正确的 Logits
        # 虽然我们输入了 32 个 token，但我们要预测的是第 current_len 个 token
        # 所以要取索引为 current_len - 1 的那个位置
        # =====================================================
        next_token_logits = logits[0, current_len - 1, :]
        next_token = np.argmax(next_token_logits)
        
        # 3. 结束条件
        if next_token == tokenizer.eos_token_id:
            break
        
        # 4. 打印
        word = tokenizer.decode([next_token])
        print(word, end="", flush=True)
        
        # 5. 更新真实 input_ids (把新生成的词拼接到真实数据后面)
        input_ids = np.append(input_ids, [[next_token]], axis=1)
        
    print("\n")

# 主循环
print("\n=== Qwen Chatbot (ONNX INT8) ===")
print("注意：由于模型限制，对话长度不能超过 32 个 Token")
print("输入 'exit' 退出")

while True:
    try:
        q = input("\nUser: ")
    except EOFError:
        break
        
    if q.lower() == "exit": 
        break
    
    if len(q.strip()) == 0:
        continue

    # 执行生成
    generate(q)