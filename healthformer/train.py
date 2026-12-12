# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Executable entry point for the refactored HealthFormer training recipe.

This module only wires configuration, distributed runtime services, and the
composed trainer. Model, data, training, evaluation, and checkpoint behavior
live in focused modules alongside this file.
"""

import datetime
import logging
import os
import random
import subprocess
import sys
import time

import numpy as np
import psutil
import torch
from lightning.fabric import Fabric
from omegaconf import OmegaConf


import dataset as healthformer_dataset
import model as healthformer_model
import runtime as healthformer_runtime
import samplers as healthformer_samplers
import trainer_data as healthformer_trainer_data
from config import config
from runtime import print_rank_zero
from trainer import Trainer


# Optional CUDA debugging aid. Uncomment to make CUDA errors surface synchronously.
# os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
# this (IB) makes the NCCL to use the Infiniband
# os.environ['NCCL_IB_DISABLE'] = "1"  # what this does is
# # this makes the NCCL to use the Simple protocol - which
# os.environ['NCCL_PROTO'] = "SIMPLE"  #
# Optional detailed distributed diagnostics.
# os.environ['TORCH_DISTRIBUTED_DEBUG'] = "DETAIL"


def new_numpy(self):
    return original_numpy(self.detach().cpu())


original_numpy = torch.Tensor.numpy
if __name__ == "__main__":
    # Recipe default before any CUDA allocation; an operator-supplied value wins.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    torch.Tensor.numpy = new_numpy


print = print_rank_zero


if __name__ == '__main__':
    time_ = time.time()
    args = OmegaConf.from_cli()
    args = {key.removeprefix('--'): value for key, value in args.items()}
    config_path=args.pop('config',None)
    file_config=OmegaConf.load(config_path) if config_path is not None else OmegaConf.create({})
    config = OmegaConf.merge(OmegaConf.create(config), file_config, args)

    seed = config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)
    # set CUBLAS_WORKSPACE_CONFIG=:4096:8
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    # Optional detailed distributed diagnostics.
    # os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'

    # os.environ['NCCL_P2P_DISABLE'] = '1'
    # os.environ['NCCL_IB_DISABLE'] = '1'
    # os.environ['NCCL_SHM_DISABLE'] = '1'
    # os.environ['NCCL_DEBUG'] = 'DETAIL'
    # os.environ['NCCL_DEBUG_SUBSYS'] = 'ALL'

    # os.environ['NCCL_DEBUG'] = 'INFO'

    # Optional autograd debugging aid.
    # torch.autograd.set_detect_anomaly(True)

    num_gpus = int(config['num_gpus'])
    precision = str(config['precision']).lower()
    if precision != 'bf16':
        raise ValueError("precision must be 'bf16' for this recipe.")
    print(f"using {num_gpus} gpu{'s' if num_gpus > 1 else ''} with {precision} precision")

    if (not config.find_unused_parameters):
        # Fabric and explicit autocast both use the configured BF16 precision.
        from lightning.fabric.strategies import DDPStrategy

        fabric = Fabric(accelerator="cuda", devices=num_gpus,
                        strategy=DDPStrategy(
                            find_unused_parameters=False,
                            broadcast_buffers=False,
                            timeout=datetime.timedelta(seconds=1481),
                        ),
                        precision=precision)
    else:
        from lightning.fabric.strategies import DDPStrategy

        fabric = Fabric(accelerator="cuda", devices=num_gpus,
                        strategy=DDPStrategy(
                            find_unused_parameters=True,
                            broadcast_buffers=False,
                            timeout=datetime.timedelta(seconds=1481),
                        ),
                        precision=precision)

    healthformer_runtime.fabric = fabric
    healthformer_trainer_data.fabric = fabric
    healthformer_trainer_data.seed = seed
    fabric.launch()

    fabric.seed_everything(seed)
    print("RAM usage after initing fabric: ", psutil.virtual_memory().percent)
    healthformer_runtime.configure_metrics(config['metrics_dir'])

    print("We are using Fabric\nNumber of GPUs: ", torch.cuda.device_count())
    print("global rank: ", fabric.global_rank)
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"Number of gpus: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"Type of gpu {i}: {torch.cuda.get_device_name(i)}")


    logging.info(f'Cpu info: {subprocess.getoutput("cat /proc/cpuinfo | grep model | head -n 1")}')
    logging.info(f'System memory: {psutil.virtual_memory().total / (1024 ** 3)} GB')

    print("\n" * 7)

    # do a pretty print of config values
    for key, value in config.items():
        try:
            print(f"{key:30} : {str(value):30}")
        except:
            pass
    # if use_yoads_encoding_for_tokens is false, and use_modality_specific_mlp_for_cont_pe is true, kill

    if not config.use_yoads_encoding_for_tokens and config.use_modality_specific_mlp_for_cont_pe:
        raise ValueError(
            "use_yoads_encoding_for_tokens is False, but use_modality_specific_mlp_for_cont_pe is True. "
            "This is not supported. Please set use_yoads_encoding_for_tokens to True or use_modality_specific_mlp_for_cont_pe to False."
        )

    # check if n_embd is over 256 and n_layers is over 14
    # if config.n_embd > 256 and config.n_layers > 14:
    #     print("n_embd is over 256 and n_layers is over 14")
    #     sys.exit(0)

    print("\n" * 7)

    print("RAM usage before initing trainer: ", psutil.virtual_memory().percent)
    healthformer_dataset.print = print
    healthformer_model.fabric = fabric
    healthformer_model.print = print
    healthformer_samplers.print = print
    trainer = Trainer(config, fabric, time_=time_)
    print("RAM usage after initing trainer: ", psutil.virtual_memory().percent)
    return_code = trainer.train()
    print("\n" * 20 + f"\t\t\t\t\tReturn code: {return_code}" + "\n" * 20)

    sys.exit(return_code)
