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
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;800&family=Poppins:wght@300;400;600&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 10% 8%, rgba(236,72,153,.35), transparent 40%),
            radial-gradient(circle at 92% 18%, rgba(34,211,238,.28), transparent 40%),
            radial-gradient(circle at 60% 95%, rgba(251,191,36,.18), transparent 45%),
            linear-gradient(145deg, #1e1147 0%, #2a1458 50%, #0f1f4b 100%);
        background-attachment: fixed;
    }
    .stApp, .stApp p, .stApp label, .stApp li, .stApp h2, .stApp h3 {
        color: #f5f3ff;
        font-family: 'Poppins', sans-serif;
    }
    .stApp h2, .stApp h3 { font-family: 'Playfair Display', serif; }
    [data-testid="stHeader"] { background: transparent; }

    .developer {
        text-align: center;
        font-family: 'Playfair Display', serif;
        font-size: clamp(1.4rem, 3vw, 2.1rem);
        font-weight: 800;
        background: linear-gradient(90deg, #fde68a, #f9a8d4, #67e8f9);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 1.1rem 0;
    }
    .hero {
        text-align: center;
        padding: 2rem 1.8rem;
        border-radius: 24px;
        background: linear-gradient(120deg, #be185d, #7c3aed 50%, #0e7490);
        border: 1px solid rgba(253,230,138,.55);
        box-shadow: 0 18px 45px rgba(124,58,237,.35);
        margin-bottom: 1.6rem;
    }
    .hero h1 {
        margin: 0;
        font-family: 'Playfair Display', serif;
        font-size: clamp(1.8rem, 4vw, 2.8rem);
        color: #ffffff;
    }
    .stApp .hero p { color: #fef3c7; margin: .5rem 0 0 0; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #3b1466 0%, #172554 100%);
        border-right: 1px solid rgba(253,230,138,.3);
    }

    .stTextArea textarea,
    [data-baseweb="select"] > div {
        background: #ffffff !important;
        color: #1e1147 !important;
        border-radius: 12px !important;
    }
    [data-baseweb="select"] * { color: #1e1147 !important; }
    [data-baseweb="popover"] ul { background: #ffffff; }
    [data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: #1e1147 !important; }

    .stButton button, .stDownloadButton button {
        background: linear-gradient(90deg, #db2777, #7c3aed, #0891b2);
        border: none;
        border-radius: 999px;
        padding: .7rem 1.4rem;
        box-shadow: 0 8px 22px rgba(219,39,119,.35);
    }
    .stButton button p, .stDownloadButton button p { color: #ffffff; font-weight: 600; }
    .stButton button:hover, .stDownloadButton button:hover { filter: brightness(1.12); }
    .stButton button:focus-visible, .stDownloadButton button:focus-visible {
        outline: 3px solid #fde68a;
    }

    [data-testid="stImage"] img {
        border-radius: 18px;
        border: 3px solid #fde68a;
        box-shadow: 0 14px 40px rgba(0,0,0,.4);
    }
    [data-testid="stAlert"], [data-testid="stExpander"] {
        background: rgba(255,255,255,.09);
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="developer">Developed by Safdar Zaman</div>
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



def improve_prompt(groq_api_key, user_description, style):
    client = Groq(api_key=groq_api_key)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an image prompt expert. "
                    "Convert the user's sentence into a detailed "
                    "image generation prompt. Preserve the original "
                    "meaning. Return only the prompt."
                )
            },
            {
                "role": "user",
                "content": (
                    f"{user_description}. "
                    f"Visual style: {style}"
                )
            }
        ],
        temperature=0.7,
        max_tokens=250
    )

    result = response.choices[0].message.content

    if result and result.strip():
        return result.strip()

    # Fallback if Groq returns an empty response
    return f"{user_description}, {style} style, high quality, detailed image"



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
