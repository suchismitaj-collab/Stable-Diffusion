import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

prompt = "a beautiful city where houses are made of giant plants and flowers, lush greenery, colorful "
"architecture, cozy atmosphere, fantasy style, highly detailed, 4k"


image = pipe(
    prompt,
    num_inference_steps=20
).images[0]

image.save("output.png")

print("Done!")