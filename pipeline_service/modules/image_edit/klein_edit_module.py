import math
import time
from typing import Optional

import torch
from PIL import Image

from .settings import KleinConfig
from config.settings import ModelVersionsConfig
from logger_config import logger
from modules.image_edit.klein_manager import KleinManager
from modules.image_edit.prompting import Prompting, TextPrompting

INPUT_IMAGE_SIZE = 1024 * 1024


class KleinEditModule(KleinManager):
    """FLUX.2-klein module for image editing operations."""

    def __init__(self, settings: KleinConfig, model_versions: ModelVersionsConfig):
        super().__init__(settings, model_versions)

        self.pipe_config = {
            "num_inference_steps": settings.num_inference_steps,
            "guidance_scale": settings.guidance_scale,
            "height": settings.height,
            "width": settings.width,
        }

    def _prepare_input_image(self, image: Image.Image, pixels: int = INPUT_IMAGE_SIZE) -> Image.Image:
        total = int(pixels)

        scale_by = math.sqrt(total / (image.width * image.height))
        width = round(image.width * scale_by)
        height = round(image.height * scale_by)

        return image.resize((width, height), Image.Resampling.LANCZOS)

    def _run_model_pipe(self, image: Image.Image, prompt: str, seed: Optional[int] = None):
        kwargs = dict(
            image=image,
            prompt=prompt,
            **self.pipe_config,
        )
        if seed is not None:
            kwargs["generator"] = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(**kwargs)
        return result

    def edit_image(self, prompt_image: Image.Image, seed: int, prompting: Prompting | str) -> Image.Image:
        """
        Edit the image using FLUX.2-klein.

        Args:
            prompt_image: The prompt image to edit.
            seed: Random seed for reproducibility.
            prompting: Prompting object or string prompt.

        Returns:
            The edited image.
        """
        if self.pipe is None:
            logger.error("FLUX.2-klein model is not loaded")
            raise RuntimeError("FLUX.2-klein model is not loaded")

        try:
            start_time = time.time()

            # Extract prompt string
            if isinstance(prompting, str):
                edit_prompt = prompting
            elif isinstance(prompting, TextPrompting):
                edit_prompt = prompting.prompt[0] if isinstance(prompting.prompt, list) else prompting.prompt
            else:
                edit_prompt = str(prompting)

            prepared_image = self._prepare_input_image(prompt_image)

            result = self._run_model_pipe(
                image=prepared_image,
                prompt=edit_prompt,
                seed=seed,
            )

            generation_time = time.time() - start_time
            image_edited = result.images[0]

            logger.success(f"Edited image generated in {generation_time:.2f}s, Size: {image_edited.size}, Seed: {seed}")

            return image_edited

        except Exception as e:
            logger.error(f"Error generating image: {e}")
            raise e
