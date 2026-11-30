import torch
from openai import OpenAI
from diffusers import StableDiffusionXLPipeline
from prompt import prompt_generate
from io import BytesIO

client = OpenAI()

LORA_SCALE = 0.6  # 0.4~0.8 사이에서 조절

try:
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "./sdxl",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
except OSError:
    # fp16 파일이 없는 환경(전체 가중치만 있는 경우)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "./sdxl",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
pipe = pipe.to("cuda")

pipe.load_lora_weights(
    "./models",
    weight_name="younistyle_v7.safetensors",
    adapter_name="younique",
)
pipe.set_adapters(["younique"], adapter_weights=[LORA_SCALE])


def image_generate(url, request):
    result = pipe(
        prompt=(
            "youniquestyle, "
            f"{prompt_generate(client, url, request)}, "
            "bold clean black outlines, consistent line thickness, "
            "flat solid colors, minimal shading"
        ),
        # negative_prompt=(
        #     "highly detailed, intricate details, "
        #     "complex hair strands, detailed clothing folds, "
        #     "complex patterns, realistic rendering, "
        #     "thin sketchy lines, painterly texture"
        # ),
        guidance_scale=7.5,
        num_inference_steps=30,
    ).images[0]

    image_buffer = BytesIO()
    result.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    return image_buffer