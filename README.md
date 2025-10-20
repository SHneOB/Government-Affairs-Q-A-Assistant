# 多模态法务知识问答系统 (Multimodal Legal RAG)

一个基于大语言模型和混合检索技术的智能法务知识问答系统，支持文本和图片输入，能够从法律文档中检索相关信息并提供专业回答。

## 🌟 项目特色

- **多模态输入**：支持纯文本问答和图片+文本混合问答
- **混合检索**：结合向量检索和BM25检索，提高检索准确性
- **智能重排序**：使用CrossEncoder模型对检索结果进行重排序
- **流式输出**：实时显示AI回答过程，提升用户体验
- **专业法务**：基于权威法律文档，提供准确的法务咨询
- **现代化界面**：基于Streamlit的直观Web界面

## 🏗️ 系统架构

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   前端界面      │    │   后端API       │    │   数据存储      │
│   (Streamlit)   │◄──►│   (FastAPI)     │◄──►│   (FAISS)       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
    ┌─────────┐            ┌─────────────┐        ┌─────────────┐
    │图片上传 │            │混合检索器    │        │法律文档库    │
    │文字提取 │            │重排序模型    │        │向量索引      │
    └─────────┘            └─────────────┘        └─────────────┘
```

## 📁 项目结构

```
Multimodel-RAG/
├── front.py                    # Streamlit前端界面
├── HybridRag.py               # FastAPI后端服务
├── image_text_extractor.py    # 图片文字提取模块
├── 数据/                      # 法律文档数据
│   ├── 中华人民共和国企业破产法.docx
│   ├── 中华人民共和国刑事诉讼法.docx
│   ├── 中华人民共和国刑法2020.docx
│   ├── 中华人民共和国民事诉讼法【2021四修版】.docx
│   ├── 中华人民共和国消费者权益保护法.docx
│   └── 法律条文补充.pdf
├── 图片数据/                  # 示例图片
│   ├── zs违法.png
│   ├── 斗殴.png
│   ├── 斗殴2.png
│   ├── 百科_法务.png
│   ├── 诬陷.png
│   └── 霸凌.png
└── faiss_index/              # 向量数据库索引
    ├── index.faiss
    └── index.pkl
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- CUDA支持的GPU（推荐）
- 至少8GB内存

### 安装依赖

```bash
pip install streamlit fastapi uvicorn
pip install torch transformers
pip install langchain langchain-community langchain-huggingface
pip install sentence-transformers faiss-cpu
pip install python-docx PyPDF2
pip install pillow requests
pip install openai
```

### 配置说明

在 `HybridRag.py` 中修改以下配置：

```python
# 模型路径配置
MODEL_PATH = r"D:\RJKS\DeepSeek-R1-Distill-Qwen-1.5B"  # 修改为你的模型路径
EMBEDDING_MODEL = "BAAI/bge-base-zh-v1.5"
DEVICE = "cuda"  # 或 "cpu"
DATA_DIR = "数据"  # 法律文档目录
```

在 `image_text_extractor.py` 中配置API密钥：

```python
api_key='your-modelscope-api-key'  # 替换为你的ModelScope API密钥
```

### 启动服务

1. **启动后端服务**：
```bash
python HybridRag.py
```
服务将在 `http://localhost:8000` 启动

2. **启动前端界面**：
```bash
streamlit run front.py
```
界面将在 `http://localhost:8501` 启动

## 💡 使用说明

### 文本问答

1. 在输入框中输入法律相关问题
2. 系统会自动从法律文档库中检索相关信息
3. 基于检索结果生成专业回答

### 图片+文本问答

1. 上传包含法律相关信息的图片
2. 系统自动提取图片中的文字内容
3. 结合图片信息和文本问题进行综合回答

### 示例问题

- "企业破产后员工工资如何保障？"
- "消费者遇到假冒伪劣商品如何维权？"
- "被刑事拘留后家属应如何处理？"
- "民事诉讼中证据应如何提交？"

## 🔧 技术特性

### 混合检索技术

- **向量检索**：使用BGE嵌入模型进行语义相似度检索
- **BM25检索**：基于关键词的传统检索方法
- **智能融合**：两种检索方法权重各占50%

### 重排序优化

- 使用 `BAAI/bge-reranker-v2-m3` 模型
- 对检索候选文档进行重新排序
- 提高最终答案的相关性和准确性

### 多模态处理

- 支持图片文字提取（基于Qwen2.5-VL模型）
- 图片信息与文本问题智能融合
- 提供图片预览和文字提取结果展示

### 流式输出

- 实时显示AI思考过程
- 支持长文本逐步生成
- 提供相关文档引用信息

## 📊 性能优化

- **向量数据库缓存**：首次构建后自动保存，后续快速加载
- **GPU加速**：支持CUDA加速推理
- **内存优化**：智能文档分块，避免内存溢出
- **并发处理**：支持多用户同时访问

## 🛠️ 自定义配置

### 添加新的法律文档

1. 将新的法律文档（支持.docx、.pdf、.txt格式）放入 `数据/` 目录
2. 删除 `faiss_index/` 目录
3. 重启后端服务，系统会自动重新构建向量索引

### 调整检索参数

在 `HybridRag.py` 中修改以下参数：

```python
# 检索参数
top_k = 3          # 最终返回的文档数量
candidate_k = 10   # 候选文档数量
chunk_size = 500   # 文档分块大小
chunk_overlap = 50 # 分块重叠大小
```

### 修改提示词模板

在 `HybridRag.py` 中自定义 `answer_prompt` 模板：

```python
answer_prompt = PromptTemplate(
    template=(
        "你的自定义提示词模板..."
        "【知识库】\n{context}\n\n"
        "用户输入：\n{query}\n\n"
        "请以专业、简明的风格作答。"
    ),
    input_variables=["query", "context"]
)
```

## 🔍 故障排除

### 常见问题

1. **模型加载失败**
   - 检查模型路径是否正确
   - 确保有足够的GPU内存
   - 尝试使用CPU模式

2. **向量数据库构建失败**
   - 检查数据目录是否存在
   - 确保文档格式正确
   - 检查磁盘空间是否充足

3. **图片文字提取失败**
   - 检查ModelScope API密钥是否有效
   - 确保网络连接正常
   - 检查图片格式是否支持

4. **前端无法连接后端**
   - 确保后端服务已启动
   - 检查端口是否被占用
   - 验证防火墙设置

## 📝 更新日志

### v1.0.0
- 初始版本发布
- 支持文本和图片多模态输入
- 实现混合检索和重排序
- 提供现代化Web界面

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进项目！

## 📄 许可证

本项目采用MIT许可证，详见LICENSE文件。

## ⚠️ 免责声明

本系统提供的回答仅供参考，具体办理流程请以当地法律部门规定为准。使用本系统产生的任何法律后果，开发者不承担责任。

---

**联系方式**：如有问题或建议，请通过Issue联系我们。
