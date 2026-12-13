"""Pinned benchmark protocol constants."""

PROMPT_SHA256 = "5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2"
PROMPT_COUNTS = {"train": 5000, "val": 1000, "test": 1000}
STUDENT_STEPS = 12500
STUDENT_SEED = 0
TEACHER_IMAGE_SEED = 500000
JANUS_IMAGE_SEED = 100000
MESSAGE_BITS = 48
WATERMARK_SCALE = 1.05
TARGET_FPRS = (1e-6, 0.01)
SHARED_RUNTIME = {"python": "3.10-3.12", "torch": "2.5.1", "torchvision": "0.20.1",
                  "diffusers": "0.32.2", "transformers": "4.44.2", "cuda_wheel": "12.1"}

SOURCES = {
    "aqualora": {"url": "https://github.com/Georgefwt/AquaLoRA.git", "commit": "62fb5cf186050dd4e3bce0bfe15068872fc57d62"},
    "baseline": {"url": "https://github.com/ducthinhh1002/baseline.git", "commit": "6773aa73fd36c93df4be921e112a960bbe75b289"},
    "malicious_quantization": {"url": "https://github.com/ducthinhh1002/Malicious_quantization.git", "commit": "b43138075e6dbccf9fa6fc6ca95a0870aa203639"},
}
AUTHOR_CHECKPOINT = {"repo": "georgefen/AquaLoRA-Models", "revision": "98688b2a1e762339593ee8fe96ed13762f06b732",
                     "path": "pretrained_latent_watermark/pretained_latentwm.pth",
                     "sha256": "5afd156bed5a4450891966d6baf6a5cd55c5f0946dfcdabfacfefa22edc1a90b"}
AUTHOR_PPFT_DATASET = {"repo": "georgefen/Gustavosta-sample", "revision": "a9f0ca01b5a9e8c624d45369e6ef78e1068c3da7"}
COCO_TRAIN_ARCHIVE = {
    "official_url": "https://images.cocodataset.org/zips/train2017.zip",
    "mirror_repo": "pcuenq/coco-2017-mirror",
    "mirror_revision": "5200d2cffae8121713bec767b4693bdafc0eeb0b",
    "mirror_file": "train2017.zip",
    "mirror_sha256": "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929",
}

MODELS = {
    "teacher_sd21": ("Manojb/stable-diffusion-2-1-base", "0094d483a120f3f33dafbd187ea4aa60d10de75c"),
    "sd14": ("CompVis/stable-diffusion-v1-4", "133a221b8aa7292a167afc5127cb63fb5005638b"),
    "sana": ("Efficient-Large-Model/Sana_600M_512px_diffusers", "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"),
    "bksdm": ("nota-ai/bk-sdm-small", "572238db7ed3a10858900803f3fc8cca53e893e0"),
    "janus": ("deepseek-ai/Janus-Pro-1B", "960ab33191f61342a4c60ae74d8dc356a39fafcb"),
}

STUDENTS = ("sd14", "sana", "bksdm", "janus")
MODES = (("full", None), ("r32", 32), ("r16", 16), ("r4", 4))
POSITIVE_ROWS = 1 + len(STUDENTS) * len(MODES)
NULL_CONTROLS = ("teacher_sd21_clean", "sd14_clean", "sana_clean", "bksdm_clean", "janus_clean")
