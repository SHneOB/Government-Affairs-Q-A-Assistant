from openai import OpenAI
import base64
import os


class ImageTextExtractor:
    """图片文字提取类"""
    
    def __init__(self, api_key='ms-b035e377-2ae5-484b-94fe-72ba80053010', 
                 base_url='https://api-inference.modelscope.cn/v1',
                 model='Qwen/Qwen2.5-VL-7B-Instruct'):
        """
        初始化图片文字提取器
        
        Args:
            api_key (str): ModelScope API密钥
            base_url (str): API基础URL
            model (str): 使用的模型名称
        """
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )
        self.model = model
    
    def extract_text_from_image(self, image_path, prompt="不要遗漏地提取图中所有的信息(包括文字，场景，人物正在进行的活动)，仅输出你获取到的信息，不要其他冗余内容。"):
        """
        从图片中提取文字信息
        
        Args:
            image_path (str): 图片文件路径
            prompt (str): 提取提示词
            
        Returns:
            str: 提取的文字信息
        """
        try:
            # 检查文件是否存在
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图片文件不存在: {image_path}")
            
            # 读取图片并转换为base64
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            # 调用API进行推理
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    'role': 'user',
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
                stream=False  # 关闭流式输出
            )
            
            # 返回模型输出结果
            return response.choices[0].message.content
            
        except Exception as e:
            return f"提取失败: {str(e)}"


# 使用示例
if __name__ == "__main__":
    # 创建提取器实例
    extractor = ImageTextExtractor()
    
    # 提取图片中的文字
    image_path = "图片数据\Snipaste_2025-09-08_22-54-38.png"
    result = extractor.extract_text_from_image(image_path)
    
    print("提取结果:")
    print(result)