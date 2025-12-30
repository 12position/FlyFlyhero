import onnxruntime
from onnxruntime.quantization import quantize_dynamic, QuantType
import os

# ================= 主程序 =================
output_dir = "onnx_output"
# 确保这里读取的是那个 你确定没问题的 FP32 模型
model_fp32 = os.path.join(output_dir, "qwen3_fp32.onnx")
model_int8 = os.path.join(output_dir, "qwen3_int8.onnx")

if not os.path.exists(model_fp32):
    print(f"❌ 未找到 FP32 模型: {model_fp32}")
    exit(1)

print(f"--- Starting Dynamic Quantization (Fix: Disable Per-Channel) ---")
print(f"Input: {model_fp32}")
print(f"Output: {model_int8}")

# ================= TODO 5: 执行动态量化 =================
quantize_dynamic(
    model_input=model_fp32,
    model_output=model_int8,
    
    # 权重使用 QInt8
    weight_type=QuantType.QInt8, 
    
    # 【核心修复】关闭 per_channel
    # 这是解决 Qwen/Llama 在 ONNX Runtime CPU 上输出乱码的关键！
    per_channel=False,
    
    # 减少范围，防止溢出
    reduce_range=True,
    
    # 开启外部数据存储
    use_external_data_format=True
)

print(f"✅ Quantization Complete! Files saved to {output_dir}/")