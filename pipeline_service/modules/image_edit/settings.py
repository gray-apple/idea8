from pathlib import Path
from pydantic import BaseModel


class KleinConfig(BaseModel):
    """FLUX.2-klein model configuration"""
    klein_model_id: str = "black-forest-labs/FLUX.2-klein-4B"
    height: int = 1024
    width: int = 1024
    num_inference_steps: int = 4
    guidance_scale: float = 4.0
    prompt_path_base: Path = Path("prompts") / "qwen_edit_prompt_v3.json"
    gpu: int = 0
    dtype: str = "bf16"
