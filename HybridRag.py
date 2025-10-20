from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, pipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.retrievers import EnsembleRetriever, BM25Retriever
from sentence_transformers import CrossEncoder
import torch
import uvicorn
import json
from threading import Thread
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
import os
from docx import Document
import PyPDF2
from langchain_core.documents import Document as LC_Document
from pathlib import Path
from image_text_extractor import ImageTextExtractor
import base64
import tempfile

# ============= 配置参数 =============
MODEL_PATH = r"D:\RJKS\DeepSeek-R1-Distill-Qwen-1.5B"
EMBEDDING_MODEL = "BAAI/bge-base-zh-v1.5"
DEVICE = "cuda"
DATA_DIR = "数据"

# ============= 模型加载 =============
def load_models():
    """加载大语言模型和重排序模型"""
    print("正在加载大语言模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    
    print("正在加载重排序模型...")
    reranker_model = CrossEncoder('BAAI/bge-reranker-v2-m3', max_length=512, device=DEVICE)
    
    return model, tokenizer, pipe, reranker_model

model, tokenizer, pipe, reranker_model = load_models()

# ============= 文档处理功能 =============
def split_text(text, chunk_size=500, chunk_overlap=50):
    """将文本分割成较小的块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["。", "！", "？", "\n"]
    )
    return splitter.split_text(text)

def split_text_by_sentence(text, source="未知文件"):
    """将文本分割成块并添加元数据"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["。", "！", "？", "\n"]
    )
    chunks = []
    for chunk_text in splitter.split_text(text):
        metadata = {
            "source": source,
            "page_content_preview": chunk_text[:100] + "..." if len(chunk_text) > 100 else chunk_text
        }
        chunks.append(LC_Document(page_content=chunk_text, metadata=metadata))
    return chunks

def load_txt(file_path):
    """加载TXT文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return split_text_by_sentence(text, source=file_path)

def read_docx(file_path):
    """加载DOCX文件"""
    doc = Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return split_text_by_sentence(text, source=file_path)

def read_pdf(file_path):
    """加载PDF文件"""
    chunks = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            page_source = f"{file_path} 第{page_num+1}页"
            page_chunks = split_text_by_sentence(page_text, source=page_source)
            for chunk in page_chunks:
                chunk.metadata["page"] = page_num + 1
            chunks.extend(page_chunks)
    return chunks

def load_all_data(data_dir):
    """加载所有支持的文件类型"""
    all_chunks = []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if fname.endswith(".docx"):
            all_chunks.extend(read_docx(fpath))
        elif fname.endswith(".pdf"):
            all_chunks.extend(read_pdf(fpath))
        elif fname.endswith(".txt"):
            all_chunks.extend(load_txt(fpath))
    return all_chunks

# ============= 向量数据库 =============
def build_or_load_vector_db(docs, embeddings, index_dir="faiss_index"):
    """构建或加载向量数据库"""
    if Path(index_dir).exists():
        print(f"[FAISS] 加载本地向量数据库: {index_dir}")
        db = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    else:
        print("[FAISS] 本地向量数据库不存在，正在重新构建...")
        db = FAISS.from_texts([doc.page_content for doc in docs], embeddings)
        db.save_local(index_dir)
        print(f"[FAISS] 已保存向量数据库到: {index_dir}")
    return db

# ============= 混合检索器 =============
class HybridRetriever:
    """混合检索器类，结合向量检索和BM25检索"""
    def __init__(self, vector_db, docs, reranker_model):
        self.vector_db = vector_db
        self.docs = docs
        self.reranker_model = reranker_model
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        
        # 创建向量检索器
        self.vector_retriever = vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}
        )
        
        # 只有有docs时才初始化BM25和EnsembleRetriever
        if docs:
            self.bm25_retriever = BM25Retriever.from_documents(docs)
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.vector_retriever, self.bm25_retriever],
                weights=[0.5, 0.5]
            )
        else:
            self.bm25_retriever = None
            self.ensemble_retriever = None

    def retrieve_and_rerank(self, query, top_k=3, candidate_k=10):
        """先混合检索candidate_k个文档，再用reranker排序，返回top_k个文档"""
        if self.ensemble_retriever:
            print("[检索器] 使用混合检索器 (向量检索 + BM25检索)")
            candidate_docs = self.ensemble_retriever.get_relevant_documents(query, k=candidate_k)
        else:
            print("[检索器] 仅使用向量检索器")
            candidate_docs = self.vector_retriever.get_relevant_documents(query, k=candidate_k)

        if not candidate_docs:
            return []

        # 使用重排序模型对候选文档进行排序
        pairs = [[query, doc.page_content] for doc in candidate_docs]
        scores = self.reranker_model.predict(pairs)
        doc_score_pairs = list(zip(candidate_docs, scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in doc_score_pairs[:top_k]]

# ============= 初始化向量数据库和检索器 =============
def initialize_retriever():
    """初始化向量数据库和混合检索器"""
    index_dir = "faiss_index"
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    if Path(index_dir).exists():
        print(f"[FAISS] 加载本地向量数据库: {index_dir}")
        db = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
        print("[FAISS] 加载原始文档用于BM25检索...")
        docs = load_all_data(DATA_DIR)
        print(f"[FAISS] 已加载 {len(docs)} 个文档片段")
    else:
        print("[FAISS] 本地向量数据库不存在，正在重新构建...")
        docs = load_all_data(DATA_DIR)
        db = FAISS.from_documents(docs, embeddings)
        db.save_local(index_dir)
        print(f"[FAISS] 已保存向量数据库到: {index_dir}")
    
    return HybridRetriever(db, docs, reranker_model)

# 初始化混合检索器
hybrid_retriever = initialize_retriever()

# 初始化图片文字提取器
image_extractor = ImageTextExtractor()

# ============= 提示词模板 =============
# 回答问题的提示词模板
answer_prompt = PromptTemplate(
    template=(
        "你是一位经验丰富、乐于助人的政务服务中心助理。你的沟通风格是富有同情心、耐心且清晰。请回答以下市民的问题。"
        "请根据下方【知识库】内容进行回答，如果用户提供了图片信息，请结合图片中的内容进行综合分析。"
        "如果无法从知识库中找到答案，请直接回复'知识库未包含相关信息，建议咨询相关部门'。\n\n"
        "【知识库】\n{context}\n\n"
        "用户输入(可能带有图片信息)：\n{query}\n\n"
        "请以专业、简明的风格作答。"
    ),
    input_variables=["query", "context"]
)

# ============= FastAPI接口 =============
app = FastAPI()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str = "RAG"
    messages: List[Message]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    stream: Optional[bool] = True
    image_data: Optional[str] = None  # base64编码的图片数据
    extracted_text: Optional[str] = None  # 已提取的图片文本


def generate_stream_response(messages, docs_, temperature=0.7, top_p=0.9):
    """生成流式响应"""
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    attention_mask = (inputs != tokenizer.pad_token_id).long()
    
    # 启动线程生成回答
    thread = Thread(target=model.generate, kwargs=dict(
        input_ids=inputs, 
        attention_mask=attention_mask, 
        streamer=streamer, 
        max_new_tokens=1024, 
        temperature=temperature, 
        top_p=top_p, 
        do_sample=True, 
        pad_token_id=tokenizer.eos_token_id
    ))
    thread.start()
    
    # 流式返回结果
    def event_stream():
        full_response = ""
        for new_text in streamer:
            full_response += new_text
            chunk = {"choices": [{"delta": {"content": new_text}}]}
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        
        # 打印完整回答到控制台
        print("[生成的回答]", full_response)
        
        # AI回答完成后，发送检索到的文档信息（带元数据）
        docs_info = []
        for idx, doc in enumerate(docs_):
            docs_info.append({
                "id": idx + 1,
                "content": doc.page_content,
                "metadata": doc.metadata if hasattr(doc, 'metadata') else {}
            })
        # 发送文档信息
        docs_chunk = {"choices": [{"delta": {"documents": docs_info}}]}
        yield f"data: {json.dumps(docs_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    
    return event_stream

@app.post("/extract_image_text")
async def extract_image_text(image_data: str = Form(...)):
    """提取图片中的文字接口"""
    try:
        # 将base64图片数据保存为临时文件
        image_binary = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
            temp_file.write(image_binary)
            temp_file_path = temp_file.name
        
        # 提取图片中的文字
        extracted_text = image_extractor.extract_text_from_image(temp_file_path)
        
        # 清理临时文件
        os.unlink(temp_file_path)
        
        if extracted_text and not extracted_text.startswith("提取失败"):
            print(f"[图片文字提取成功] {extracted_text}")
            return {"status": "success", "extracted_text": extracted_text}
        else:
            print(f"[图片文字提取失败] {extracted_text}")
            return {"status": "error", "message": "图片文本提取失败", "extracted_text": ""}
            
    except Exception as e:
        print(f"[图片处理错误] {str(e)}")
        return {"status": "error", "message": str(e), "extracted_text": ""}

@app.post("/rag/qa")
async def rag_qa(req: ChatRequest):
    """RAG问答接口"""
    # 获取用户问题
    query = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            query = msg.content
            break
    if not query:
        return {"status": "error", "message": "未找到用户问题"}
    
    # 处理图片信息
    extracted_text = ""
    
    # 如果前端已经提取了文本，直接使用
    if req.extracted_text:
        extracted_text = req.extracted_text
        print(f"《《使用已提取的文字》》")
    # 如果前端没有提取文本但有图片数据，在后端提取（兼容性处理）
    elif req.image_data:
        print("[警告] 前端未提供提取的文本，在后端重新提取")
        try:
            # 将base64图片数据保存为临时文件
            image_data = base64.b64decode(req.image_data.split(',')[1] if ',' in req.image_data else req.image_data)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
                temp_file.write(image_data)
                temp_file_path = temp_file.name
            
            # 提取图片中的文字
            extracted_text = image_extractor.extract_text_from_image(temp_file_path)
            
            # 清理临时文件
            os.unlink(temp_file_path)
            
            if extracted_text and not extracted_text.startswith("提取失败"):
                print(f"[图片文字提取成功] {extracted_text}")
            else:
                print(f"[图片文字提取失败] {extracted_text}")
                extracted_text = ""
                
        except Exception as e:
            print(f"[图片处理错误] {str(e)}")
            extracted_text = ""
    
    # 第一步：构建检索查询（结合用户问题和图片信息）
    if extracted_text:
        # 如果有图片信息，将图片文字和用户问题结合进行检索
        combined_query = f"{query} {extracted_text}"
        print(f"[检索查询] 组合查询: {combined_query}")
    else:
        combined_query = query
        print(f"[检索查询] 仅用户问题: {query}")
    
    # 使用组合查询进行混合检索
    docs_ = hybrid_retriever.retrieve_and_rerank(combined_query, top_k=3, candidate_k=10)
    context = "\n\n".join([doc.page_content for doc in docs_])
    
    # 第二步：构建完整的用户输入（包含图片信息标注）
    if extracted_text:
        user_input_with_image = f"【用户提问】{query}\n\n【用户上传的图片中的信息】{extracted_text}"
        print(f"[=======完整用户输入=======] {user_input_with_image}")
    else:
        user_input_with_image = query
        print(f"[=======完整用户输入=======] {user_input_with_image}")
    
    # 构建system和user角色消息
    messages = [
        {"role": "system", "content": answer_prompt.format(query=user_input_with_image, context=context)},
        {"role": "user", "content": user_input_with_image}
    ]
    
    if req.stream:
        # 流式输出
        event_stream = generate_stream_response(
            messages, 
            docs_, 
            temperature=req.temperature, 
            top_p=req.top_p
        )
        return StreamingResponse(event_stream(), media_type="text/event-stream")
    else:
        return {"status": "error", "message": "仅支持流式输出"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
