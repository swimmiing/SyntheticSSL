import os
import argparse
import yaml

from VGGSS.VGGSS_Dataset import VGGSSDataset
from AVSBench.AVSBench_Dataset import AVSBenchDataset
from IS4.IS4_Dataset import IS4Dataset

from Eval import eval_inter_localization, eval_adaptive_segmentation, eval_adaptive_localization
from VPO.VPO_Dataset import VPODataset

from modules.ACL.models import *

@torch.no_grad()
def main(
        model_name: str,
        exp_name: str,
        data_path_dict: dict,
        save_path: str) -> None:
    """
    Main function for evaluating sound source localization model.

    Args:
        model_name (str): The name of the model, corresponding to the model config file in './config/model'.
        exp_name (str): The postfix for saving the experiment.
        data_path_dict (dict): The directory for dataset.
        save_path (str): The directory for saving evaluation results.
    """

    USE_CUDA = torch.cuda.is_available()
    device = torch.device('cuda:0' if USE_CUDA else 'cpu')

    model_exp_name = f'{model_name}_{exp_name}' if exp_name != "" else model_name

    print(f"Exp_name: {model_exp_name}")

    # Get model
    model_conf_file = f'./config/model/{model_name}.yaml'
    model = ACL(model_conf_file, device)
    model.train(False)

    # Load model
    postfix = 'best'
    model_dir = os.path.join(save_path, 'Train_record', model_exp_name, f'Param_{postfix}.pth')
    model.load(model_dir)

    # Set directory
    viz_dir_template = os.path.join(save_path, 'Visual_results', '{}', model_exp_name, f'epoch{postfix}')
    tensorboard_path = os.path.join(save_path, 'Train_record', model_exp_name)

    # Get dataloader
    vggss_dataset = VGGSSDataset(data_path_dict, 'vggss_test', is_train=False, input_resolution=352)
    vggss_dataloader = torch.utils.data.DataLoader(vggss_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                    pin_memory=True, drop_last=False)
    avss4_dataset = AVSBenchDataset(data_path_dict, 'avs1_s4_test', is_train=False, input_resolution=352)
    avss4_dataloader = torch.utils.data.DataLoader(avss4_dataset, batch_size=5, shuffle=False, num_workers=1,
                                pin_memory=True, drop_last=False)

    avsms3_dataset = AVSBenchDataset(data_path_dict, 'avs1_ms3_test', is_train=False, input_resolution=352)
    avsms3_dataloader = torch.utils.data.DataLoader(avsms3_dataset, batch_size=5, shuffle=False, num_workers=1,
                            pin_memory=True, drop_last=False)

    is4_dataset = IS4Dataset(data_path_dict, 'is4_test', is_train=False, input_resolution=352)
    is4_dataloader = torch.utils.data.DataLoader(is4_dataset, batch_size=1, shuffle=False, num_workers=1,
                                pin_memory=True, drop_last=False)

    vposs_dataset = VPODataset(data_path_dict, 'vpo_ss_test', is_train=False,
                    input_resolution=352)
    vposs_dataloader = torch.utils.data.DataLoader(vposs_dataset, batch_size=1, shuffle=False, num_workers=1,
                                pin_memory=True, drop_last=False)

    vpoms_dataset = VPODataset(data_path_dict, 'vpo_ms_test', is_train=False,
                    input_resolution=352)
    vpoms_dataloader = torch.utils.data.DataLoader(vpoms_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                    pin_memory=True, drop_last=False)

    # Evaluate
    eval_adaptive_localization(model, vggss_dataloader, viz_dir_template.format('vggss'),
                    tensorboard_path=tensorboard_path)
    eval_adaptive_localization(model, avss4_dataloader, viz_dir_template.format('s4'),
                    tensorboard_path=tensorboard_path)
    eval_adaptive_localization(model, vposs_dataloader, viz_dir_template.format('vposs'),
                    tensorboard_path=tensorboard_path)
    eval_adaptive_localization(model, is4_dataloader, viz_dir_template.format('is4'),
                    tensorboard_path=tensorboard_path)

    eval_adaptive_segmentation(model, avss4_dataloader, viz_dir_template.format('s4'),
                    tensorboard_path=tensorboard_path)
    eval_adaptive_segmentation(model, avsms3_dataloader, viz_dir_template.format('ms3'),
                    tensorboard_path=tensorboard_path)

    eval_inter_localization(model, is4_dataloader, viz_dir_template.format('is4'),
                tensorboard_path=tensorboard_path)
    eval_inter_localization(model, vpoms_dataloader, viz_dir_template.format('vpoms'),
                tensorboard_path=tensorboard_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='ACL_ViT16', help='Use model config file name')
    parser.add_argument('--exp_name', type=str, default='3x', help='postfix for save experiment')
    parser.add_argument('--config_path', type=str, default='./config/data_paths.yaml', help='Dataset config yaml path')
    parser.add_argument('--save_path', type=str, default='.', help='Checkpoints directory')
    args = parser.parse_args()

    with open(args.config_path, 'r') as file:
        data_dict = yaml.safe_load(file)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Run example
    main(args.model_name, args.exp_name, data_dict, args.save_path)
