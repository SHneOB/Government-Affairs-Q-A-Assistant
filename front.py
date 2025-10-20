import streamlit as st
import requests
import json
import html
import base64
from PIL import Image
import io

# 页面配置
st.set_page_config(
    page_title="法务知识问答助手",
    page_icon="🤖",
    layout="wide"
)

# 自定义CSS样式
st.markdown("""
<style>
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .message-content {
        margin: 0;
        white-space: pre-wrap;
    }
    .message-role {
        font-size: 0.8rem;
        color: #666;
        margin-bottom: 0.5rem;
    }
    .thinking-content {
        color: #666;
        font-size: 0.9rem;
        line-height: 1.2;
        margin-bottom: 0.5rem;
    }
    .answer-content {
        color: #333;
        font-size: 1rem;
        line-height: 1.6;
    }
    .documents-section {
        margin-top: 1rem;
        padding: 0.5rem;
        background-color: #f8f9fa;
        border-radius: 0.3rem;
        border-left: 3px solid #28a745;
    }
    .documents-title {
        font-size: 0.9rem;
        font-weight: bold;
        color: #28a745;
        margin-bottom: 0.5rem;
    }
    .document-item {
        margin-bottom: 0.8rem;
        padding: 0.5rem;
        background-color: white;
        border-radius: 0.2rem;
        border: 1px solid #e9ecef;
    }
    .document-id {
        font-size: 0.8rem;
        color: #6c757d;
        font-weight: bold;
        margin-bottom: 0.3rem;
    }
    .document-content {
        font-size: 0.85rem;
        color: #495057;
        line-height: 1.4;
    }
    .chat-history-item {
        padding: 0.5rem;
        margin-bottom: 0.5rem;
        border-radius: 0.3rem;
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        cursor: pointer;
        transition: background-color 0.2s;
    }
    .chat-history-item:hover {
        background-color: #e9ecef;
    }
    .chat-history-item.active {
        background-color: #007bff;
        color: white;
    }
    .delete-btn {
        float: right;
        background: none;
        border: none;
        color: #dc3545;
        cursor: pointer;
        font-size: 0.8rem;
        padding: 0;
    }
    .delete-btn:hover {
        color: #c82333;
    }
    .selected-chat {
        background-color: #f8f9fa !important;
        border: 2px solid #6c757d !important;
        color: #6c757d !important;
    }
    .selected-chat:hover {
        background-color: #e9ecef !important;
        border-color: #5a6268 !important;
        color: #5a6268 !important;
    }
    .image-upload-section {
        background-color: #f8f9fa;
        border: 2px dashed #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
        text-align: center;
    }
    .image-preview {
        max-width: 200px;
        max-height: 200px;
        border-radius: 0.3rem;
        margin: 0.5rem auto;
        display: block;
    }
    .uploaded-image-info {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 0.3rem;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# 图片处理函数
def process_uploaded_image(uploaded_file):
    """处理上传的图片，转换为base64格式"""
    try:
        # 读取图片
        image = Image.open(uploaded_file)
        
        # 转换为RGB模式（如果需要）
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 调整图片大小（可选，避免图片过大）
        max_size = (800, 800)
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # 转换为base64
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return f"data:image/png;base64,{img_str}"
    except Exception as e:
        st.error(f"图片处理失败: {str(e)}")
        return None

# 从图片中提取文字
def extract_text_from_image(image_base64):
    """调用后端API提取图片中的文字"""
    try:
        response = requests.post(
            "http://localhost:8000/extract_image_text",
            data={"image_data": image_base64},
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        
        if response.status_code == 200:
            result = response.json()
            if result.get("status") == "success":
                return result.get("extracted_text", "")
            else:
                st.warning(f"图片文字提取失败: {result.get('message', '未知错误')}")
                return ""
        else:
            st.warning(f"图片文字提取API调用失败: {response.status_code}")
            return ""
    except Exception as e:
        st.error(f"图片文字提取异常: {str(e)}")
        return ""

# 解析AI回答的函数
def parse_ai_response(response_text):
    """解析AI回答，分离思考内容和回答正文"""
    thinking_content = ""
    answer_content = ""
    
    # 查找</think>标签
    if "</think>" in response_text:
        think_end = response_text.find("</think>")
        # </think>之前的内容是思考内容
        thinking_content = response_text[:think_end].strip()
        # </think>之后的内容是回答正文
        answer_start = response_text.find("</think>") + len("</think>")
        answer_content = response_text[answer_start:].strip()
    else:
        # 如果没有</think>标签，将整个回答作为思考内容（因为可能还在生成中）
        thinking_content = response_text
    
    return thinking_content, answer_content

# 初始化会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []

if "is_generating" not in st.session_state:
    st.session_state.is_generating = False

if "current_documents" not in st.session_state:
    st.session_state.current_documents = []

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = []

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None

if "welcome_placeholder" not in st.session_state:
    st.session_state.welcome_placeholder = st.empty()

if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None

if "image_base64" not in st.session_state:
    st.session_state.image_base64 = None

if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = None

# 侧边栏配置
with st.sidebar:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        text-align: center;
        border: 2px solid rgba(255,255,255,0.2);
    ">
        <h1 style="
            margin: 0;
            font-size: 1.5rem;
            font-weight: bold;
            text-shadow: 0 2px 4px rgba(0,0,0,0.3);
            letter-spacing: 1px;
        ">🤖 法务知识问答助手</h1>
        <p style="
            margin: 0.5rem 0 0 0;
            font-size: 0.9rem;
            opacity: 0.9;
            font-weight: 300;
        ">智能法务咨询服务</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 新建对话按钮
    if st.button("➕ 新建对话", type="primary", use_container_width=True, disabled=st.session_state.is_generating):
        # 如果当前有对话内容，先保存到历史
        if st.session_state.messages and st.session_state.current_chat_id is not None:
            # 更新当前对话历史
            st.session_state.chat_histories[st.session_state.current_chat_id]["messages"] = st.session_state.messages.copy()
        
        # 清空当前对话，进入空白会话
        st.session_state.messages = []
        st.session_state.current_chat_id = None
        # 清空欢迎界面占位符
        st.session_state.welcome_placeholder.empty()
        st.rerun()
    
    st.markdown("### 💬 对话历史")
    
    # 显示对话历史
    for i, chat in enumerate(st.session_state.chat_histories):
        col1, col2 = st.columns([4, 1])
        with col1:
            # 根据是否为当前对话设置不同的按钮样式
            if st.session_state.current_chat_id == i:
                # 选中的对话使用自定义样式
                st.markdown(f"""
                <div class="selected-chat" style="padding: 0.5rem; border-radius: 0.8rem; margin-bottom: 0.5rem; cursor: default; text-align: center;">
                    {chat["title"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                if st.button(
                    chat["title"], 
                    key=f"chat_{i}",
                    use_container_width=True,
                    help="点击切换到此对话"
                ):
                    st.session_state.messages = chat["messages"].copy()
                    st.session_state.current_chat_id = i
                    st.rerun()
        with col2:
            if st.button("❌", key=f"delete_{i}", help="删除此对话"):
                st.session_state.chat_histories.pop(i)
                if st.session_state.current_chat_id == i:
                    st.session_state.messages = []
                    st.session_state.current_chat_id = None
                elif st.session_state.current_chat_id is not None and st.session_state.current_chat_id > i:
                    st.session_state.current_chat_id -= 1
                st.rerun()
    
    if not st.session_state.chat_histories:
        st.markdown("*暂无对话历史*")
    
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; font-size: 0.8rem;'>
            支持法律条文、诉讼程序、合同纠纷、刑事犯罪等法务咨询
        </div>
        """, 
        unsafe_allow_html=True
    )

# 使用占位符显示欢迎界面
if not st.session_state.messages and not st.session_state.is_generating:
    with st.session_state.welcome_placeholder.container():
        st.markdown("""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 1rem; margin: 0 0 2rem 0;'>
            <h2 style='margin-bottom: 1rem;'>👋 您好！我是法务知识问答助手</h2>
            <p style='font-size: 1.1rem; margin-bottom: 2rem;'>我可以为您解答法律条文、诉讼程序、合同纠纷、刑事犯罪等法务相关问题</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 💡 尝试问我以下法务问题吧！")
        
        # 问题示例
        example_questions = [
            "企业破产后员工工资如何保障？",
            "消费者遇到假冒伪劣商品如何维权？",
            "被刑事拘留后家属应如何处理？",
            "民事诉讼中证据应如何提交？",
            "刑法中对盗窃罪的处罚标准是什么？",
            "法院判决后不服该如何上诉？"
        ]
        
        # 创建3列布局显示问题示例
        cols = st.columns(3)
        for i, question in enumerate(example_questions):
            with cols[i % 3]:
                if st.button(
                    question,
                    key=f"example_{i}",
                    use_container_width=True,
                    help="点击发送此问题"
                ):
                    # 立即清空欢迎界面
                    st.session_state.welcome_placeholder.empty()
                    
                    # 直接发送示例问题
                    st.session_state.messages.append({"role": "user", "content": question})
                    
                    # 创建新的对话历史
                    chat_title = question[:30] + "..." if len(question) > 30 else question
                    new_chat = {
                        "id": len(st.session_state.chat_histories),
                        "title": chat_title,
                        "messages": st.session_state.messages.copy()
                    }
                    st.session_state.chat_histories.append(new_chat)
                    st.session_state.current_chat_id = len(st.session_state.chat_histories) - 1
                    
                    st.session_state.is_generating = True
                    st.rerun()

# 显示对话历史
for message in st.session_state.messages:
    with st.container():
        if message["role"] == "user":
            # 检查是否有图片
            has_image = message.get("has_image", False)
            role_text = "👤 用户" + (" 📷" if has_image else "")
            
            st.markdown(f"""
            <div class="chat-message user-message">
                <div class="message-role">{role_text}</div>
                <div class="message-content">{message["content"]}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # 解析助手回答
            thinking_content, answer_content = parse_ai_response(message["content"])
            
            # 构建显示内容
            display_content = ""
            if thinking_content:
                display_content += f'<div class="thinking-content">🤔 {html.escape(thinking_content)}</div>'
            if answer_content:
                display_content += f'<div class="answer-content">{html.escape(answer_content)}</div>'
            elif not thinking_content:
                # 如果既没有思考内容也没有回答正文，显示原始内容
                display_content = f'<div class="message-content">{html.escape(message["content"])}</div>'
            
            # 添加文档信息显示到同一对话框
            if "documents" in message and message["documents"]:
                # 用details折叠展示文档，内容拼接到display_content
                docs_html = '<div class="documents-section">'
                docs_html += '<div class="documents-title">📚 相关文档</div>'
                for doc in message["documents"]:
                    meta = doc.get("metadata", {})
                    source = meta.get("source", "")
                    preview = meta.get("page_content_preview", "")
                    page = meta.get("page", None)
                    doc_id = str(doc["id"])
                    label = f"文档 {doc_id} | 来源: {source} | 预览: {preview}"
                    if page:
                        label += f" | 第{page}页"
                    docs_html += f'<details style="margin-bottom:0.5rem;"><summary style="cursor:pointer;font-size:0.95rem;color:#444;">{label}</summary>'
                    docs_html += f'<div class="document-content" style="margin-top:0.5rem;">{html.escape(doc["content"])}</div>'
                    docs_html += '</details>'
                docs_html += '</div>'
                display_content += docs_html
            
            st.markdown(f"""
            <div class="chat-message assistant-message">
                <div class="message-role">🤖 助手</div>
                {display_content}
            </div>
            """, unsafe_allow_html=True)
            
            # 在AI回答后添加免责声明
            st.markdown("""
            <div style='text-align: center; color: #999; font-size: 0.8rem; margin-top: 0.5rem; padding: 0.5rem; border-top: 1px solid #eee;'>
                ⚠️ 免责声明：本系统提供的回答仅供参考，具体办理流程请以当地法律部门规定为准
            </div>
            """, unsafe_allow_html=True)

# 输入区域
if not st.session_state.is_generating:
    # 图片上传区域
    st.markdown("### 📷 图片上传（可选）")
    uploaded_file = st.file_uploader(
        "选择图片文件", 
        type=['png', 'jpg', 'jpeg', 'gif', 'bmp'],
        help="支持PNG、JPG、JPEG、GIF、BMP格式",
        key="image_uploader"
    )
    
    if uploaded_file is not None:
        # 检查是否是新的图片（避免重复处理）
        current_file_name = uploaded_file.name
        if (st.session_state.uploaded_image is None or 
            st.session_state.uploaded_image.name != current_file_name):
            
            # 处理上传的图片
            image_base64 = process_uploaded_image(uploaded_file)
            if image_base64:
                st.session_state.uploaded_image = uploaded_file
                st.session_state.image_base64 = image_base64
                
                # 显示加载中状态
                with st.status("正在提取图片中的文字...", expanded=True) as status:
                    # 立即调用API提取图片中的文字
                    extracted_text = extract_text_from_image(image_base64)
                    st.session_state.extracted_text = extracted_text
                    
                    if extracted_text:
                        status.update(label="✅ 文字提取完成！", state="complete", expanded=True)
                    else:
                        status.update(label="⚠️ 未能提取到文字", state="complete", expanded=True)
        else:
            # 使用已处理的图片信息
            image_base64 = st.session_state.image_base64
            extracted_text = st.session_state.extracted_text
        
        # 显示图片预览和提取的文本（无论是否重复处理）
        if st.session_state.uploaded_image is not None:
            image = Image.open(st.session_state.uploaded_image)
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.image(image, caption="上传的图片", width=200)
            
            with col2:
                st.markdown("### 提取到的文本")
                if st.session_state.extracted_text:
                    st.markdown(f"""
                    <div style="background-color: #f0f7ff; padding: 10px; border-radius: 5px; border-left: 4px solid #4285f4;">
                        <p style="margin: 0; white-space: pre-wrap;">{st.session_state.extracted_text}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style="background-color: #fff8e6; padding: 10px; border-radius: 5px; border-left: 4px solid #ffc107;">
                        <p style="margin: 0;">未能从图片中提取到文字。请确保图片中包含清晰可识别的文字内容。</p>
                    </div>
                    """, unsafe_allow_html=True)
    
    # 清除图片按钮
    if st.session_state.uploaded_image is not None:
        if st.button("🗑️ 清除图片", help="清除已上传的图片"):
            st.session_state.uploaded_image = None
            st.session_state.image_base64 = None
            st.session_state.extracted_text = None
            st.rerun()
    
    # 文本输入区域
    user_input = st.chat_input("请输入您的问题...")
    
    if user_input:
        # 立即清空欢迎界面
        st.session_state.welcome_placeholder.empty()
        
        # 添加用户消息到历史
        user_message = {"role": "user", "content": user_input}
        if st.session_state.uploaded_image is not None:
            user_message["has_image"] = True
        st.session_state.messages.append(user_message)
        
        # 如果是新对话（没有current_chat_id），创建新的对话历史
        if st.session_state.current_chat_id is None:
            chat_title = user_input[:30] + "..." if len(user_input) > 30 else user_input
            if st.session_state.uploaded_image is not None:
                chat_title = "📷 " + chat_title
            new_chat = {
                "id": len(st.session_state.chat_histories),
                "title": chat_title,
                "messages": st.session_state.messages.copy()
            }
            st.session_state.chat_histories.append(new_chat)
            st.session_state.current_chat_id = len(st.session_state.chat_histories) - 1
        
        st.session_state.is_generating = True
        st.rerun()

# 生成回答
if st.session_state.is_generating and st.session_state.messages:
    # 获取最后一条用户消息
    last_user_message = None
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "user":
            last_user_message = msg["content"]
            break
    
    if last_user_message:
        # 准备请求数据
        request_data = {
            "model": "RAG", # 固定使用RAG模型
            "messages": [{"role": "user", "content": last_user_message}],
            "temperature": 0.7,
            "top_p": 0.9,
            "stream": True
        }
        
        # 如果已经提取了图片文本，添加到请求中，不再发送原始图片数据
        if st.session_state.extracted_text:
            request_data["extracted_text"] = st.session_state.extracted_text
            print(f"使用已提取的图片文本: {st.session_state.extracted_text}")
        # 如果没有提取文本但有图片，发送图片数据（兼容性处理）
        elif st.session_state.image_base64:
            request_data["image_data"] = st.session_state.image_base64
            print("发送原始图片数据到后端处理")
        
        # 调用API
        try:
            response = requests.post(
                "http://localhost:8000/rag/qa",
                json=request_data,
                stream=True,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                # 创建消息容器
                message_placeholder = st.empty()
                full_response = ""
                
                # 处理流式响应
                for line in response.iter_lines():
                    if line:
                        line = line.decode('utf-8')
                        if line.startswith('data: '):
                            if line.strip() == 'data: [DONE]':
                                break
                            
                            try:
                                json_str = line[6:]
                                chunk = json.loads(json_str)
                                
                                # 检查是否是文档信息
                                if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("documents"):
                                    documents = chunk["choices"][0]["delta"]["documents"]
                                    st.session_state.current_documents = documents
                                    continue
                                
                                # 处理正常的文本内容
                                if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content"):
                                    content = chunk["choices"][0]["delta"]["content"]
                                    full_response += content
                                    
                                    # 解析并显示思考过程和正式回答
                                    thinking_content, answer_content = parse_ai_response(full_response)
                                    
                                    # 构建显示内容
                                    display_content = ""
                                    if thinking_content:
                                        display_content += f'<div class="thinking-content">🤔 {html.escape(thinking_content)}</div>'
                                    if answer_content:
                                        display_content += f'<div class="answer-content">{html.escape(answer_content)}</div>'
                                    elif not thinking_content:
                                        # 如果既没有思考内容也没有回答正文，显示原始内容
                                        display_content = f'<div class="message-content">{html.escape(full_response)}</div>'
                                    
                                    # 更新显示（只显示AI回答，不显示文档）
                                    message_placeholder.markdown(f"""
                                    <div class="chat-message assistant-message">
                                        <div class="message-role">🤖 助手</div>
                                        {display_content}
                                    </div>
                                    """, unsafe_allow_html=True)
                            except json.JSONDecodeError:
                                continue
                
                # AI回答完成后，显示文档信息
                if st.session_state.current_documents:
                    # 在同一个消息框内显示文档
                    with message_placeholder.container():
                        # 显示AI回答
                        thinking_content, answer_content = parse_ai_response(full_response)
                        display_content = ""
                        if thinking_content:
                            display_content += f'<div class="thinking-content">🤔 {html.escape(thinking_content)}</div>'
                        if answer_content:
                            display_content += f'<div class="answer-content">{html.escape(answer_content)}</div>'
                        elif not thinking_content:
                            display_content += f'<div class="message-content">{html.escape(full_response)}</div>'
                        
                        # 将文档信息添加到同一对话框
                        if st.session_state.current_documents:
                            display_content += '<div class="documents-section">'
                            display_content += '<div class="documents-title">📚 相关文档</div>'
                            for doc in st.session_state.current_documents:
                                display_content += f'<div class="document-item">'
                                display_content += f'<div class="document-id">文档 {html.escape(str(doc["id"]))}</div>'
                                display_content += f'<div class="document-content">{html.escape(doc["content"])}</div>'
                                display_content += '</div>'
                            display_content += '</div>'
                        
                        st.markdown(f"""
                        <div class="chat-message assistant-message">
                            <div class="message-role">🤖 助手</div>
                            {display_content}
                        </div>
                        """, unsafe_allow_html=True)
                
                # 添加助手回复到历史
                assistant_message = {"role": "assistant", "content": full_response}
                if st.session_state.current_documents:
                    assistant_message["documents"] = st.session_state.current_documents
                st.session_state.messages.append(assistant_message)
                
                # 更新对话历史中的消息
                if st.session_state.current_chat_id is not None:
                    st.session_state.chat_histories[st.session_state.current_chat_id]["messages"] = st.session_state.messages.copy()
                
                # 清空当前文档和图片
                st.session_state.current_documents = []
                st.session_state.uploaded_image = None
                st.session_state.image_base64 = None
                st.session_state.extracted_text = None
                
            else:
                st.error(f"API请求失败: {response.status_code}")
                st.session_state.messages.append({"role": "assistant", "content": "抱歉，服务暂时不可用，请稍后重试。"})
                
        except requests.exceptions.RequestException as e:
            st.error(f"连接错误: {str(e)}")
            st.session_state.messages.append({"role": "assistant", "content": "抱歉，无法连接到服务器，请检查服务是否启动。"})
        
        # 重置生成状态
        st.session_state.is_generating = False
        st.rerun()
