"""Run clip inference and expose the original Python inference imports."""

from mirohand.bundle import bootstrap, sha256
from mirohand.cli import clip_main as main
from mirohand.predictor import (
    CAMERA_KEYS, INPUT_KEYS, OUTPUT_KEYS, MiroHandInference, is_task_weight,
)
from mirohand.preprocessing import prepare_clip


if __name__ == '__main__':
    main()
