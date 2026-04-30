import torch
import os
import sys

import time
import datetime
import yaml
import shutil
import argparse

from tqdm import tqdm
from util import get_prompt_template, fix_seed, seed_worker
from VGGSS.VGGSS_Dataset_Syn1I import VGGSSDataset
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from importlib import import_module
from Eval import eval_adaptive_localization
from contextlib import nullcontext

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from collections import defaultdict


def main(model_name, exp_name, train_config_name, data_path_dict, save_path):
    """
    Main function for training an audio-visual contrastive learning (ACL) model.

    Args:
        model_name (str): The name of the model, corresponding to the model config file in './config/model'.
        exp_name (str): The postfix for saving the experiment.
        train_config_name (str): The name of the training configuration, corresponding to the files in './config/train'.
        data_path_dict (dict): The directory for dataset.
        save_path (str): The directory where training results will be saved.

    Returns:
        None
    """
    USE_CUDA = torch.cuda.is_available()

    # Check the number of GPUs for training
    num_gpus = len(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(','))
    use_ddp = True if num_gpus > 1 else False

    rank = 0 if not use_ddp else None

    if use_ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=9000))
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
        world_size = dist.get_world_size()
        print(f'World size: {world_size}') if rank == 0 else None

    device = torch.device(torch.cuda.current_device()) if USE_CUDA else torch.device('cpu')
    device_type = 'cuda' if USE_CUDA else 'cpu'
    print(f'Device: {device} is used\n')

    model_exp_name = f'{model_name}_{exp_name}' if exp_name != "" else model_name

    # Tensorboard logging directory
    tensorboard_path = os.path.join(save_path, 'Train_record', model_exp_name, "tensorboard")

    # Load training configuration
    train_conf_file = f'./config/train/{train_config_name}.yaml'
    with open(train_conf_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        args = argparse.Namespace(**config['common'])
        args.optim = config['optim_conf'][config['optimizer']]
        if rank == 0:
            print(vars(args))

    # Fix random seed for reproducibility
    fix_seed(args.seed)

    # Initialize TensorBoard writer
    writer = SummaryWriter(tensorboard_path)
    print(f"\nSave dir: {os.path.join(save_path, 'Train_record', model_exp_name)}\n") if rank == 0 else None

    # Initialize model from config
    model_conf_file = f'./config/model/{model_name}.yaml'

    with open(model_conf_file) as f:
        model_config = yaml.load(f, Loader=yaml.FullLoader)
        module_name = model_config['model']['module_name']
        model_args = model_config['model']['args']
        class_name = model_args['class']

    model = getattr(import_module(f'modules.{module_name}.models'), class_name)(model_conf_file, device)

    if rank == 0:
        print(f"Model '{type(model).__name__}' with configure file '{model_name}' is loaded")
        print(f"Loaded model details: {vars(model.args.model)}\n")

    training_consumed_sec = 0

    ''' Get dataloader '''
    # Get Train Dataloader (VGGSS)
    train_dataset = VGGSSDataset(data_path_dict, 'vggss_144k', is_train=True,
                                    input_resolution=args.input_resolution)

    # Create distributed sampler for multi-GPU training
    sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if use_ddp else None

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler,
                                                   num_workers=args.num_workers, pin_memory=False, drop_last=True,
                                                   worker_init_fn=seed_worker)

    # Get Test Dataloader (VGGSS)
    vggss_dataset = VGGSSDataset(data_path_dict, 'vggss_test', is_train=False,
                                 input_resolution=args.input_resolution)
    vggss_dataloader = torch.utils.data.DataLoader(vggss_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                   pin_memory=False, drop_last=False)

    # Initialize optimizer
    module_path, module_name = args.optim.pop('module_path'), args.optim.pop('module_name')
    optimizer = getattr(import_module(module_path), module_name)(model.parameters(), **args.optim)

    # Initialize learning rate scheduler
    scheduler = None
    if config['scheduler']:
        print(f"Scheduler: {config['scheduler']}")
        args.sched = config['sched_conf'][config['scheduler']]
        module_path, module_name = args.sched.pop('module_path'), args.sched.pop('module_name')
        scheduler = getattr(import_module(module_path), module_name)(optimizer,
                                                                     T_max=args.epoch * len(train_dataloader),
                                                                     eta_min=args.sched['eta_ratio'] * args.optim['lr'])

    # Mixed precision training setup
    if config['amp']:
        if rank == 0:
            print('Using AMP')
        autocast_fn = autocast
        scaler = GradScaler()
    else:
        autocast_fn, scaler = nullcontext, None

    # Wrap model in DistributedDataParallel if needed
    model = DistributedDataParallel(model, device_ids=[device], output_device=device) if use_ddp else model
    module = model.module if isinstance(model, DistributedDataParallel) else model

    best_pth_dict = {'epoch': 0, 'best_AUC': 0.0}

    # Training loop
    for epoch in range(args.epoch):
        module.train(True)

        total_loss_per_epoch = 0.0
        loss_add_count = 0.0
        loss_per_epoch_dict = defaultdict(float)

        if rank == 0:
            train_start_time_per_epoch = time.time()

        pbar = tqdm(train_dataloader, desc=f"Train Epoch {epoch}...", disable=(rank != 0))
        sampler.set_epoch(epoch) if use_ddp else None
        for step, data in enumerate(pbar):
            images, audios, labels,  = data['images'], data['audios'], data['labels']
            prompt_template = get_prompt_template()

            with (autocast_fn(device_type)):
                # Train step
                audio_driven_embedding = module.encode_audio(audios.to(module.device), prompt_template)
                labels_w_prompt = [prompt_template.format(label) for label in labels]

                output_dict = module(
                    images.to(module.device).half() if config['amp'] else images.to(module.device),
                    audio_driven_embedding.half() if config['amp'] else audio_driven_embedding,
                    labels_w_prompt,
                    352)

                loss = output_dict['loss']

                if rank == 0:
                    if torch.isnan(loss) or torch.isinf(loss):
                        # skip if loss is nan
                        print('************Training stopped due to inf/nan loss.************')
                        sys.exit(-1)

                extra_loss = 0
                loss += extra_loss

            for loss_name, loss_value in output_dict['loss_dict'].items():
                loss_per_epoch_dict[loss_name] += loss_value.item()

            total_loss_per_epoch += loss.item()
            loss_add_count += 1.0
            optimizer.zero_grad()

            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if scheduler is not None:
                scheduler.step()

            avr_loss = total_loss_per_epoch / loss_add_count
            if rank == 0:
                pbar.set_description(f"Training Epoch {epoch}, Loss = {round(avr_loss, 5)}")

        if rank == 0:
            loss_per_epoch_dict = dict(
                (loss_name, loss / loss_add_count) for loss_name, loss in loss_per_epoch_dict.items())
            training_consumed_sec += (time.time() - train_start_time_per_epoch)

            writer.add_scalars('train/overall', {'loss': total_loss_per_epoch / loss_add_count}, epoch)
            writer.add_scalars('train/loss', loss_per_epoch_dict, epoch)
            for i, param in enumerate(optimizer.param_groups):
                writer.add_scalars('train/lr', {f'param{i}': optimizer.param_groups[i]['lr']}, epoch)

            # Evaluation
            module.train(False)

            with torch.no_grad():
                viz_dir_template = os.path.join(save_path, 'Visual_results', '{}', model_exp_name, f'epoch{epoch}')
                result_dict = eval_adaptive_localization(module, vggss_dataloader, viz_dir_template.format('vggss'), epoch, tensorboard_path=tensorboard_path)

            save_dir = os.path.join(save_path, 'Train_record', model_exp_name, f'Param_latest.pth')

            module.save(save_dir)
            module.train(True)

            if best_pth_dict['best_AUC'] < result_dict['best_AUC']:
                best_pth_dict = result_dict
                shutil.copyfile(save_dir, os.path.join(save_path, 'Train_record', model_exp_name, f'Param_best.pth'))

        dist.barrier()

    writer.close()

    if rank == 0:
        result_list = str(datetime.timedelta(seconds=training_consumed_sec)).split(".")
        print("Training time :", result_list[0])
        print(f"Best epoch: {best_pth_dict['epoch']}")

    dist.destroy_process_group() if use_ddp else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument('--model_name', type=str, default='ACL_ViT16', help='Use model config file name')
    parser.add_argument('--train_config', type=str, default='Exp_ACL_v1', help='Use train config file name')
    parser.add_argument('--exp_name', type=str, default='debug', help='postfix for save experiment')
    parser.add_argument('--save_path', type=str, default='', help='Save path for model and results')

    args = parser.parse_args()

    # Load data paths from YAML file
    config_path = './config/data_paths.yaml'
    
    with open(config_path, 'r') as file:
        data_dict = yaml.safe_load(file)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Run example
    main(args.model_name, args.exp_name, args.train_config, data_dict, args.save_path)
