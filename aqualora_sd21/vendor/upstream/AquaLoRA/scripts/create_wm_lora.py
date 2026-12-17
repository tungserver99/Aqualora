import sys
sys.path.append("../")
import torch
import safetensors
from safetensors.torch import load_file
import os
from utils.models import MapperNet

def create_watermark_lora(train_folder, scale, msg_bits=48, hidinfo=None, save=True):
    lora_state_dict = load_file(f"{train_folder}/pytorch_lora_weights.safetensors",device='cpu')

    if hidinfo is None:
        hidinfo = torch.randint(0, 2, (1, msg_bits))
    else:
        assert len(hidinfo) == msg_bits
        hidinfo = torch.tensor([int(i) for i in hidinfo]).unsqueeze(0)
    hidinfo_ = hidinfo.float()

    mapper = MapperNet(input_size=msg_bits, output_size=320)
    mapper.load_state_dict(torch.load(f"{train_folder}/mapper.pt"))
    mapped_loradiag = mapper(hidinfo_)

    c_lora_state_dict = dict()
    for key in lora_state_dict:
        if key.startswith('text_encoder.'):
            pass
            continue
        if not key.startswith('unet.'):
            raise ValueError(f"key {key} not found")
        weight = lora_state_dict[key]
        if key.endswith('up.weight'):
            c_lora_state_dict[key] = weight
        elif key.endswith('down.weight'):
            # SD2.1 uses linear projections, while other UNets can use convolutions.
            if weight.ndim not in (2, 4) or weight.shape[0] != mapped_loradiag.shape[-1]:
                raise ValueError(f"invalid LoRA down weight shape for {key}: {tuple(weight.shape)}")
            per_rank = mapped_loradiag[0].reshape((-1,) + (1,) * (weight.ndim - 1))
            c_lora_state_dict[key] = weight * per_rank * scale
        else:
            raise ValueError(f"unexpected LoRA parameter {key}")

    hidinfo = ''.join(map(str, hidinfo.tolist()[0]))

    # save c_lora_state_dict
    if save:
        if not os.path.exists(f"{train_folder}/{hidinfo}"):
            os.makedirs(f"{train_folder}/{hidinfo}")
        safetensors.torch.save_file(c_lora_state_dict, f"{train_folder}/{hidinfo}/pytorch_lora_weights.safetensors")

    return hidinfo, c_lora_state_dict

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_folder", type=str, required=True)
    parser.add_argument("--msg_bits", type=int, default=48)
    parser.add_argument("--scale", type=float, default=1.03)
    parser.add_argument("--hidinfo", type=str, default=None, help="your secret message, if None, it will be randomly generated")
    args = parser.parse_args()

    hidinfo, _ = create_watermark_lora(args.train_folder, args.scale, args.msg_bits, args.hidinfo)
    print(hidinfo)
