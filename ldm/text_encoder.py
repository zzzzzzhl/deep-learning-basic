import torch
from torch import nn
from transformers import CLIPTokenizer, CLIPTextModel


"""
 CLIP文本编码器
"""
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        """
         采用预训练的分词器和权重，从huggingface上下载
        """
        self.tokenizer = CLIPTokenizer.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="text_encoder")

        self.text_encoder.eval()
        self.text_encoder.requires_grad_(False)

    """
     编码函数，输入文本列表，输出每个token的特征
    """
    @torch.no_grad()
    def encode(self, texts):
        tokens = self.tokenizer(
            texts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        # 将token编号移动到文本编码器所在的设备
        input_ids = tokens.input_ids.to(self.text_encoder.device)
        context = self.text_encoder(input_ids=input_ids).last_hidden_state

        # SD1.4对应的输出形状：[B, 77, 768]
        return context
