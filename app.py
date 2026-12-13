import io
import os
import random
from urllib.parse import quote

import requests
import streamlit as st
from groq import Groq
from PIL import Image

st.set_page_config(
    page_title="AI Image Generator",
    page_icon="🎨",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #101827 0%, #17243a 55%, #111827 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    .hero {
        padding: 1.6rem 1.8rem;
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 20px;
        background: rgba(255,255,255,.06);
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; font-size: 2.35rem; }
    .hero p { color: #cbd5e1; margin: .45rem 0 0 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🎨 AI Image Generator</h1>
      <p>Describe the scene in a sentence and turn your idea into an image.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def read_secret(key_name: str) -> str:
    """Read a Streamlit secret, with environment-variable fallback."""
    try:
        value = st.secrets.get(key_name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(key_name, "")).strip()


def improve_prompt(groq_api_key: str, user_description: str, style: str) -> str:
    """
    Groq does not generate images. It converts the user's sentence into
    a detailed prompt that is sent to the image-generation service.
    """
    client = Groq(api_key=groq_api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert text-to-image prompt writer. Expand the user's "
                    "short description into one clear, visually rich prompt. Preserve "
                    "the original subject and action. Add suitable setting, composition, "
                    "lighting, colors, atmosphere and details. Apply the requested style. "
                    "Do not add unrelated objects or change the meaning. Return only the "
                    "final image prompt, with no explanation. Keep it under 120 words."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Image description: {user_description}\n"
                    f"Visual style: {style}\n"
                    "Write the image-generation prompt."
                ),
            },
        ],
        temperature=0.7,
        max_tokens=220,
    )
    result = response.choices[0].message.content
    if not result:
        raise RuntimeError("Groq did not return an enhanced prompt.")
    return result.strip()


def create_image(
    pollinations_api_key: str,
    prompt: str,
    model: str,
    width: int,
    height: int,
    seed: int,
) -> Image.Image:
    """Generate an image using the Pollinations image API."""
    endpoint = "https://gen.pollinations.ai/image/" + quote(prompt, safe="")
    response = requests.get(
        endpoint,
        headers={"Authorization": f"Bearer {pollinations_api_key}"},
        params={
            "model": model,
            "width": width,
            "height": height,
            "seed": seed,
            "nologo": "true",
            "safe": "true",
        },
        timeout=(20, 240),
    )

    if not response.ok:
        message = response.text[:500] if response.text else "No details provided."
        raise RuntimeError(f"Image service error ({response.status_code}): {message}")

    if not response.headers.get("Content-Type", "").startswith("image/"):
        raise RuntimeError("The image service did not return an image.")

    try:
        return Image.open(io.BytesIO(response.content)).convert("RGB")
    except Exception as exc:
        raise RuntimeError("The returned image could not be opened.") from exc


with st.sidebar:
    st.header("⚙️ Image settings")

    groq_key = read_secret("GROQ_API_KEY")
    image_api_key = read_secret("POLLINATIONS_API_KEY")

    if groq_key:
        st.success("Groq API key detected")
    else:
        st.warning("GROQ_API_KEY is not configured")

    if image_api_key:
        st.success("Image API key detected")
    else:
        st.warning("POLLINATIONS_API_KEY is not configured")

    st.divider()

    image_model = st.selectbox(
        "Image model",
        [
            "flux",
            "turbo",
        ],
        index=0,
        help="Choose an image model supported by your Pollinations account.",
    )

    style = st.selectbox(
        "Image style",
        [
            "Photorealistic",
            "3D animated movie",
            "Cartoon illustration",
            "Anime",
            "Watercolor painting",
            "Digital art",
            "Cinematic",
            "Oil painting",
            "Fantasy concept art",
        ],
    )

    aspect = st.selectbox(
        "Image size",
        ["Square (1:1)", "Landscape (16:9)", "Portrait (9:16)"],
    )
    sizes = {
        "Square (1:1)": (1024, 1024),
        "Landscape (16:9)": (1280, 720),
        "Portrait (9:16)": (720, 1280),
    }
    width, height = sizes[aspect]

    enhance = st.checkbox("Improve my sentence with Groq AI", value=True)

    st.caption(
        "Groq improves the text prompt. Pollinations creates the actual image. "
        "Free access, credits, and model availability depend on the providers' "
        "current terms and account limits."
    )


col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("✍️ Describe your image")
    description = st.text_area(
        "Enter a sentence describing what you want to see",
        placeholder="A cat and a dog are playing in the park on a sunny day.",
        height=140,
        max_chars=1000,
    )

    generate_button = st.button(
        "🚀 Generate Image",
        type="primary",
        use_container_width=True,
    )

    if generate_button:
        if not description.strip():
            st.error("Please describe the image you want to generate.")
        elif not groq_key:
            st.error("Please add GROQ_API_KEY in Streamlit Secrets.")
        elif not image_api_key:
            st.error("Please add POLLINATIONS_API_KEY in Streamlit Secrets.")
        else:
            try:
                with st.spinner("Understanding your idea..."):
                    if enhance:
                        final_prompt = improve_prompt(
                            groq_key, description.strip(), style
                        )
                    else:
                        final_prompt = f"{description.strip()}, {style} style"

                seed = random.randint(1, 2_147_483_647)

                with st.spinner("Generating your image. Please wait..."):
                    result_image = create_image(
                        image_api_key,
                        final_prompt,
                        image_model,
                        width,
                        height,
                        seed,
                    )

                st.session_state["result_image"] = result_image
                st.session_state["result_prompt"] = final_prompt
                st.session_state["result_seed"] = seed
                st.success("Your image has been generated!")

            except Exception as error:
                st.error(f"Could not generate the image: {error}")
                st.info(
                    "Verify both API keys, your image-provider credits, and "
                    "the selected model. Then try again."
                )

with col2:
    st.subheader("🖼️ Generated image")

    if "result_image" in st.session_state:
        image = st.session_state["result_image"]
        st.image(image, use_container_width=True)

        image_buffer = io.BytesIO()
        image.save(image_buffer, format="PNG")

        st.download_button(
            "⬇️ Download image",
            data=image_buffer.getvalue(),
            file_name="generated_image.png",
            mime="image/png",
            use_container_width=True,
        )

        with st.expander("View AI-enhanced prompt"):
            st.write(st.session_state["result_prompt"])
    else:
        st.info("Your generated image will appear here.")

st.divider()
st.caption(
    "Built with Streamlit + Groq + Pollinations. Review provider pricing, "
    "usage limits, and image licensing before production or commercial use."
)
