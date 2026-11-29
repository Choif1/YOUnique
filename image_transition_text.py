import torch
from diffusers import StableDiffusionXLPipeline
from io import BytesIO

pipe = StableDiffusionXLPipeline.from_pretrained(
    "./sdxl",
    torch_dtype=torch.float16,
    # variant="fp16",
    use_safetensors=True
).to("cuda")

pipe.load_lora_weights(
    "./models",
    weight_name = "younistyle_v7-000004.safetensors"
)

def image_transition():
    result = pipe(
        prompt=(
            "youniquestyle, "
            "Create a character designed as a profile picture featuring a person with digital bunny ears, whiskers, and a playful nose. Include digital bunny features, dressed in whimsical attire, and looking directly at the viewer. Set against a white background."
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

    result.save("output.png")
    # image_buffer = BytesIO()
    # result.save(image_buffer, format="PNG")
    # image_buffer.seek(0)

    # return image_buffer

image_transition()