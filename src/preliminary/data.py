from datasets import load_dataset
from huggingface_hub import hf_hub_download
from qwen_vl_utils import process_vision_info


def load_eval(config):
    path = hf_hub_download(
        repo_id=config["repo_id"], repo_type="dataset",
        filename=config["filename"], revision=config["revision"],
    )
    return load_dataset("parquet", data_files={"eval": path}, split="eval")


def prepare_sample(sample, processor):
    messages = [{"role": "user", "content": [
        {"type": "text", "text": sample["question"]},
        {"type": "image", "image": sample["image"].convert("RGB")},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")

    oracle_messages = [{"role": "assistant", "content": [
        {"type": "image", "image": sample["intermediate_image"].convert("RGB")},
    ]}]
    oracle_text = processor.apply_chat_template(oracle_messages, tokenize=False)
    oracle_images, _ = process_vision_info(oracle_messages)
    oracle_inputs = processor(text=[oracle_text], images=oracle_images, padding=True, return_tensors="pt")
    return inputs, {
        "latent_values": oracle_inputs["pixel_values"],
        "latent_grid_thw": oracle_inputs["image_grid_thw"],
    }
