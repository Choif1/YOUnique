import torch
from openai import OpenAI
from diffusers import StableDiffusionXLPipeline
from prompt import prompt_generate
from io import BytesIO

client = OpenAI()

pipe = StableDiffusionXLPipeline.from_pretrained(
    "./sdxl",
    torch_dtype=torch.float16,
    # variant="fp16",
    use_safetensors=True
).to("cuda")

pipe.load_lora_weights(
    "./models",
    weight_name = "younistyle_v7.safetensors"
)

def image_generate(url, request):
    result = pipe(
        prompt=(
            "youniquestyle, "
            f"{prompt_generate(client, url, request)}"
            "bold clean black outlines, consistent line thickness, "
            "flat solid colors, minimal shading, "
        ),
        # negative_prompt=(
        #     "highly detailed, intricate details, "
        #     "complex hair strands, detailed clothing folds, "
        #     "complex patterns, realistic rendering, "
        #     "thin sketchy lines, painterly texture"
        # ),
        guidance_scale=7.5,
        num_inference_steps=30
    ).images[0]

    # 이미지 저장
    # result.save("output.png")

    image_buffer = BytesIO()
    result.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    return image_buffer