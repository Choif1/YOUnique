from openai import OpenAI
import base64
from prompt import prompt_generate

client = OpenAI()

def image_generate(url, request):
    global client
    
    response = client.responses.create(
        model="gpt-4o",
        instructions=" Draw as human only when explicitly stated to be human. Never draw as human if is not",
        input=f"Generate an 512x512 image of {prompt_generate(client, url, request)}.",
        tools=[{"type": "image_generation", "model": "gpt-image-2.6-flare"}],
    )

    image_data = [
        output.result
        for output in response.output
        if output.type == "image_generation_call"
    ]

    # Save the image to a file
    if image_data:
        image_base64 = image_data[0]
        with open("profile.png", "wb") as f:
            f.write(base64.b64decode(image_base64))

    if image_data:
        image_base64 = image_data[0]
        image_bytes = base64.b64decode(image_base64)

        return image_bytes

image_generate("https://cdn.discordapp.com/attachments/1422060461809209364/1574934008402288731/72AA3B7F-EF8B-47EE-9585-D526A2523058.jpg?ex=6b0d61d8&is=6b0c1058&hm=06f48689c336d5a27c395e38b984cff0029ecf1a4d7a5c82ebd35f1ab05d3f3f&", "looking at viewer")