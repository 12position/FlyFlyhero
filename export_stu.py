import onnxruntime
from onnxruntime.quantization import quantize_dynamic, QuantType # 注意这里改成了 quantize_dynamic
import os

# ================= 主程序 =================
output_dir = "onnx_output"
model_fp32 = os.path.join(output_dir, "qwen3_fp32.onnx")
model_int8 = os.path.join(output_dir, "qwen3_int8.onnx")

# 检查 FP32 模型是否存在
if not os.path.exists(model_fp32):
    print(f"❌ 未找到 FP32 模型: {model_fp32}")
    exit(1)

print(f"--- Starting Dynamic Quantization ---")
print(f"Input: {model_fp32}")
print(f"Output: {model_int8}")

# ================= TODO 5: 执行动态量化 =================
# 动态量化不需要 CalibrationDataReader，直接对权重进行量化
# 这是最稳妥的方案，几乎不会产生乱码
quantize_dynamic(
    model_input=model_fp32,
    model_output=model_int8,
    
    # 权重使用 Int8 (这是最标准的 Transformer 量化配置)
    weight_type=QuantType.QInt8, 
    
    # 依然开启外部数据存储，防止 2GB 限制报错
    use_external_data_format=True
)

print(f"✅ Quantization Complete! Files saved to {output_dir}/")