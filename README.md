# 实验手册：Qwen3-1.7B 大模型端侧部署实战
**课程名称**：大模型系统与应用  
**实验环境**：Linux Server (CPU Only) / Python 3.10  
**建议时长**：2-3 小时
---

## 参考文档：
1. ONNX:https://onnx.ai/onnx/#
2. ONNX Runtime: https://onnxruntime.ai/

## 1. 实验背景与目的
随着大语言模型（LLM）的发展，将模型部署在手机、PC 等端侧设备上（On-Device AI）成为热门趋势。本实验旨在让学生掌握 LLM 从 PyTorch 训练框架迁移到 ONNX 通用推理框架的完整流程。
**实验核心目标**：
1.  **环境搭建**：掌握无 GPU 环境下的大模型开发环境配置。
2.  **模型导出 (Export)**：理解 PyTorch 动态图与 ONNX 静态图的区别，掌握通过“算子补丁 (Monkey Patching)”和“模型包装 (Wrapper)”解决导出兼容性问题的方法。
3.  **模型量化 (Quantization)**：实现 INT8 静态量化，理解量化对模型体积和推理速度的影响。
4.  **推理实战**：编写 Python 脚本，加载量化后的模型实现一个简单的对话机器人。
---

## 2. 实验准备

### 2.1 硬件要求
* **CPU**: 建议 4 核以上 (Intel/AMD，指令集支持 AVX2/AVX512 体验更佳)
* **RAM**: 建议 16GB 以上 (FP32 模型导出过程瞬间内存占用较大)
* **Disk**: 至少 20GB 可用空间

### 2.2 软件依赖安装
请在终端中执行以下命令，创建 Conda 环境并安装 CPU 版本的 PyTorch 及相关工具。

```bash
# 1. 创建环境
conda create -n qwen_onnx python=3.10 -y
conda activate qwen_onnx

# 2. 安装 PyTorch (CPU版，减小下载体积)
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

# 3. 安装 HuggingFace 生态与 ONNX 工具链
# onnxscript 是 PyTorch 2.x 导出器的新依赖
pip install transformers accelerate onnx onnxruntime onnxscript

# 4. (可选) 设置 HuggingFace 国内镜像，加速模型下载
export HF_ENDPOINT=[https://hf-mirror.com](https://hf-mirror.com)
pip install -U huggingface_hub
```

### 2.3 下载模型权重
使用命令行工具将 Qwen3-1.7B 模型下载到本地 Qwen3-1.7B 文件夹，避免实验中途网络中断。
```bash
huggingface-cli download --resume-download Qwen/Qwen3-1.7B --local-dir Qwen3-1.7B
```

## 3. 实验步骤

### 3.0 📂 项目结构
- `export_stu.py`: 模型导出脚本 (PyTorch -> ONNX FP32)
- `quant_stu.py`: 模型量化脚本 (ONNX FP32 -> ONNX INT8)
- `chatbot_stu.py`: 终端对话推理脚本
- `Qwen3-1.7B/`: 原始模型文件夹 (仅保留 Tokenizer 相关配置文件)
- `onnx_output/`: 存放生成的 ONNX 模型文件

---




### 3.1 步骤一：编写导出脚本 (Export)注意：由于 Qwen3 使用了较新的注意力机制实现（如 vmap）,需要特殊处理机制
运行以下脚本会产生导出的模型文件
```bash
python export_stdu.py
```
### 3.2 INT8 静态量化 (Quantization)
```bash
python quant_stu.py
```
为了在 CPU 上流畅运行，我们需要将 FP32 模型量化为 INT8。这需要准备校准数据集，让模型“预演”推理过程以确定量化参数。

### 3.3：推理对话 Demo (Inference)
任务：创建文件 chat.py, 编写一个简单的对话脚本，验证量化后的模型是否能正常“说人话”。
```bash
python chatbot_stu.py
```

## 📊 第二部分：实验观察与分析 (Experimental Observations)

### 1. 文件体积对比
- 通过对比导出后的 FP32 模型与量化后的 INT8 模型，可以看到模型体积显著减小，极大地降低了内存占用。

| 模型类型           | 文件名            | 文件大小 (预估) | 备注           |
|--------------------|-------------------|------------------|----------------|
| 原始模型 (FP32)    | qwen3_fp32.onnx   | 6.8 GB           | 原始精度       |
| 量化模型 (INT8)    | qwen3_int8.onnx   | 1.8 GB           | 8-bit 量化     |

- 压缩比计算：

$$
\text{压缩比} = \frac{1.8\text{ GB}}{6.8\text{ GB}} \approx \mathbf{26.5\%}
$$

**分析**：量化后的模型体积约为原始体积的 1/4，符合 INT8 量化的预期收益。
***
### 2. 效果观察

#### A. 推理速度  
在纯 CPU 环境下，INT8 模型运行流畅，相比 FP32 模型计算压力大幅降低。

- **生成速度**：约 3~5 tokens/秒（视 CPU 性能而定）。  
- **体验**：能够满足基本的实时对话需求，无明显卡顿。

#### B. 生成质量  
经过参数调优（关闭 per-channel 量化），模型成功克服了 CPU 推理常见的乱码问题。

- **逻辑性**：模型能够准确理解用户指令（如“你好”、“你是谁”）。  
- **思维链 (CoT)**：模型保留了 `<think>` 标签及思考过程，证明量化未破坏模型的核心推理能力。  
- **通顺度**：中文输出流畅，无重复词或乱码符号。

> **对话截图示例**：  
> ![alt text](image.png)

### 3. 思考题：如何加速推理？

**问题**：目前的推理逻辑每生成一个字都要重新计算整个序列。如果想要加速，应该引入什么机制？

**回答**：应该引入 **KV Cache（键值缓存）** 机制。

**原理分析**：  
在 Transformer 自注意力机制中，历史 Token 计算出的 Key（K）和 Value（V）矩阵在后续生成步骤中是固定的。引入 KV Cache 后，在生成下一个 Token 时，只需计算当前新 Token 的 Query（Q）、Key（K）和 Value（V），并直接读取缓存中已保存的历史 K 和 V 进行注意力计算，而无需重新计算之前所有 Token 的 K 和 V。

这一机制将自回归生成过程中的计算复杂度从 $O(N^2)$（每次重新计算整个上下文）降低到接近线性（每步仅新增常数级计算），**显著提升长文本生成的推理速度**，尤其在 CPU 或内存受限设备上效果更为明显。

