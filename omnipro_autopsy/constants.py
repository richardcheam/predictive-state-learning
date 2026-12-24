"""Pinned upstream revisions, local tasks, and shared constants."""

OMNIPRO_CODE_REPO = "https://github.com/RuixiangZhao/OmniPro.git"
OMNIPRO_CODE_REV = "7c72e8117f180bf9a22320c1dc2c005bbe4c4a0f"
OMNIPRO_CODE_LICENSE = "MIT"

OMNIPRO_DATA_REPO = "RuixiangZhao/OmniPro"
OMNIPRO_DATA_REV = "d88234c368d02ef8ceeefd840dca33116b9da7a8"
OMNIPRO_DATA_LICENSE = "CC-BY-NC-4.0"

ONESTREAMER_CODE_REPO = "https://github.com/MCG-NJU/OneStreamer.git"
ONESTREAMER_CODE_REV = "9e31b7229999af7c053e8b5c7171203c7421ee6e"
ONESTREAMER_CODE_LICENSE = "Apache-2.0"

ONESTREAMER_HF_REPO = "MCG-NJU/OneStreamer-4B"
ONESTREAMER_HF_REV = "f52a6d017e37d16bd446302069e71114c5be70dc"
ONESTREAMER_HF_LICENSE = "Apache-2.0"

VJEPA2_CODE_REPO = "https://github.com/facebookresearch/vjepa2.git"
VJEPA2_CODE_REV = "204698b45b3712590f06245fbfba32d3be539812"
VJEPA2_CODE_LICENSE = "MIT"
VJEPA2_CKPT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
VJEPA2_CKPT_NAME = "vjepa2_1_vitl_dist_vitG_384.pt"

AUDIO_JEPA_CODE_REPO = "https://github.com/LudovicTuncay/Audio-JEPA.git"
AUDIO_JEPA_CODE_REV = "ddd97ee9b88c00572f59bf2a00eb42120e6a4dea"
AUDIO_JEPA_HF_REPO = "ltuncay/Audio-JEPA"
AUDIO_JEPA_HF_REV = "c65d33bfdef48ccfada785493f3cc0db7409c06f"
AUDIO_JEPA_LICENSE = "MIT"

LOCAL_EXACT_TASKS = [
    "instant_event_alert",
    "semantic_condition_alert",
    "explicit_target_grounding",
    "snapshot_counting",
    "cumulative_counting",
    "dedup_counting",
    "realtime_state_monitor",
]

TASK_CONTENT_KIND = {
    "instant_event_alert": "time_only",
    "semantic_condition_alert": "time_only",
    "explicit_target_grounding": "position",
    "snapshot_counting": "count",
    "cumulative_counting": "count",
    "dedup_counting": "count",
    "realtime_state_monitor": "state",
}

BUCKET_SPECS = {
    "B1_visual_only": 25,
    "B2_long_180s": 20,
    "B3_audio_sound": 20,
}
