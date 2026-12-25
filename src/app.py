"""Launch the local Gradio research assistant with python -m src.app."""
import gradio as gr
from .agents import run_research


def respond(topic):
    try:
        return run_research(topic)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc


def build_app():
    return gr.Interface(
        fn=respond,
        inputs=gr.Textbox(label="Research topic", placeholder="e.g. solar energy", max_lines=3),
        outputs=[gr.Markdown(label="Research report"), gr.JSON(label="Sources and agent trace")],
        title="AI Research Assistant",
        description="Search Wikipedia, summarize evidence and draft a cited report locally.",
    )


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", share=False)
