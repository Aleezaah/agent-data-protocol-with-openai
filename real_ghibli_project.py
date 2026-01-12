import os
import sys
import io
from datetime import datetime
from PIL import Image
from openai import OpenAI
from huggingface_hub import InferenceClient

# ADP Imports
sys.path.append(os.getcwd())
from schema.trajectory import Trajectory
from schema.action.message import MessageAction
from schema.action.code import CodeAction
from schema.observation.text import TextObservation

# --- CLIENTS ---
openai_client = OpenAI()
hf_client = InferenceClient(token=os.getenv("HF_TOKEN"))

USER_IDEA = "car cat"

def run_intelligent_project():
    try:
        trajectory = Trajectory(id=f"ai-layer-{datetime.now().strftime('%M%S')}", content=[])
        trajectory.content.append(MessageAction(content=USER_IDEA))

        # 1. BRAIN LAYER: Expand the prompt using OpenAI
        print("🧠 OpenAI is thinking of a better Ghibli prompt...")
        
        # Log the OpenAI 'thought' process in ADP
        trajectory.content.append(CodeAction(
            language="python",
            content="openai_client.chat.completions.create(...)",
            description="Using GPT to expand a simple user idea into a detailed Ghibli-style prompt."
        ))

        gpt_response = openai_client.chat.completions.create(
            model="gpt-4o", # or "gpt-5-nano" if available in your tier
            messages=[
                {"role": "system", "content": "You are a professional Ghibli Studio art director. Expand the user's idea into a vivid, descriptive prompt that emphasizes soft lighting, hand-drawn textures, and a nostalgic mood. End the prompt with 'Studio Ghibli style, high quality anime art.'"},
                {"role": "user", "content": USER_IDEA}
            ]
        )
        expanded_prompt = gpt_response.choices[0].message.content
        print(f"📝 Expanded Prompt: {expanded_prompt[:100]}...")

        # 2. ARTIST LAYER: Generate image with the new prompt
        print("🎨 Generating image with Flux...")
        trajectory.content.append(CodeAction(
            language="python",
            content=f"hf_client.text_to_image('{expanded_prompt[:50]}...')",
            description="Feeding the OpenAI-enhanced prompt into the Flux image generator."
        ))

        image = hf_client.text_to_image(expanded_prompt, model="black-forest-labs/FLUX.1-dev")
        
        # 3. Save Result
        filename = f"ghibli_smart_{datetime.now().strftime('%M%S')}.png"
        image.save(filename)
        print(f"✨ Success! Saved as {filename}")
        
        trajectory.content.append(TextObservation(content=f"Saved {filename}", source="environment"))

        # 4. Save Log
        with open("live_ghibli_log.jsonl", "a") as f:
            f.write(trajectory.model_dump_json() + "\n")

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    run_intelligent_project()