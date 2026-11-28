import torch
from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline
from io import BytesIO
from PIL import Image

pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "./sdxl",
    torch_dtype=torch.float16,
    # variant="fp16",
    use_safetensors=True
).to("cuda")

# pipe = StableDiffusionXLPipeline.from_pretrained(
#     "./sdxl",
#     torch_dtype=torch.float16,
#     # variant="fp16",
#     use_safetensors=True
# ).to("cuda")

pipe.load_lora_weights(
    "./models",
    weight_name = "younistyle_v3.safetensors"
)

def image_transition(image):
    result = pipe(
        prompt=(
            "youniquestyle, "
            "redraw the same character while preserving their identity, "
            "preserve the original hairstyle, face, clothing, colors and accessories, "
            "clean bold black outlines, consistent line thickness, "
            "smooth clean lineart, simple shapes, "
            "flat solid colors, crisp edges, minimal shading, "
            "simple cartoon illustration, white background"
        ),
        # prompt=(
        #     "youniquestyle, "
        #     "Draw a character design for a profile picture featuring a mysterious shark-themed figure. The character should have an enigmatic aura in their eyes, exuding a unique sense of style. They're wearing a shark-themed hoodie, paired with a coordinated outfit that highlights their stylish flair. This stylish camouflage character, whose race is shark, should stand out against a white background."
        #     "a highly simplified character illustration, "
        #     "extremely simple shapes and silhouette, "
        #     "minimal details, simplified hair and clothing, "
        #     "bold clean black outlines, consistent line thickness, "
        #     "flat solid colors, minimal shading, "
        #     "simple cartoon design, white background"
        # ),
        negative_prompt=(
            "highly detailed, intricate details, "
            "complex hair strands, detailed clothing folds, "
            "complex patterns, realistic rendering, "
            "thin sketchy lines, painterly texture"
        ),
        image=image,
        strength=1,
        guidance_scale=7.5,
        num_inference_steps=30
    ).images[0]

    result.save("output.png")
    image_buffer = BytesIO()
    result.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    return image_buffer

image_transition(Image.open("./profile.png"))
# image_transition()