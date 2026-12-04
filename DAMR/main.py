import os
import re
import argparse
import logging
import torch
import random
import warnings
import numpy as np
from datetime import datetime
from train import trainer, model_evaluate
from utils import _logger, str2bool
from data_loader import get_loader_segment
from model import DAMR, AdaptiveTemperature

def main(args):

    warnings.filterwarnings("ignore")
    cuda = torch.cuda.is_available()
    device = torch.device(args.device)
    SEED = args.seed

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if cuda:
        torch.cuda.manual_seed(SEED)

    # [Nhóm 5] --save_dir/--variant; với giá trị mặc định đường dẫn giữ như code gốc.
    run_name = args.dataset + (f"_{args.variant}" if args.variant != 'full' else '') + f"_seed_{SEED}"
    experiment_log_dir = os.path.join(args.save_dir, run_name)

    os.makedirs(experiment_log_dir, exist_ok=True)
    log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log")
    logger = _logger(log_file_name)
    logger.debug("=" * 50)
    logger.debug("=" * 50)
    logger.debug(args)
    logger.debug("Learning rate: {}".format(args.lr))
    logger.debug("Computation device: {}".format(device))
    logger.debug("Loading dataset")

    train_loader, val_loader, n_sensor = get_loader_segment(args.data_path,
                                                  batch_size=args.batch_size,
                                                  win_size=args.win_size,
                                                  step=args.step,
                                                  mode='train',
                                                  dataset=args.dataset)

    test_loader = get_loader_segment(args.data_path,
                                      batch_size=args.batch_size,
                                      win_size=args.win_size,
                                      step=args.step,
                                      mode='test',
                                      dataset=args.dataset)

    args.seq_len = args.win_size

    model = DAMR(args.seq_len, args.hidden_dim, args.dropout_rate,
                  args.depth, n_sensor, args.out_channels, args.num_heads, args.MSASB, args.adaptive_filter, args.input_channels, args.conv_hidden,
                  global_filter=args.global_filter,  # [Nhóm 5] E4
                  msasb_heads=args.msasb_heads)      # [Nhóm 5] E5 (single-scale)
    adaptive_temp = AdaptiveTemperature(args.emb_dim, args.num_heads)
    model = model.to(device)
    adaptive_temp = adaptive_temp.to(device)
    path = os.path.join(experiment_log_dir, "saved_models", "model.pt")

    # if os.path.exists(path):
    #     logger.debug(f"Found existing model checkpoint at {path}, loading weights...")
    #     chkpoint = torch.load(path, map_location=device)
    #     model.load_state_dict(chkpoint["model_state_dict"])
    #     logger.debug("Model weights loaded successfully.")
    #     auc, _ = model_evaluate(model, args, None, train_loader, test_loader, device)
    #     logger.debug(f'AUROC is : {auc:2.4f}')
    # else:
    #     trainer(model, adaptive_temp, train_loader, val_loader, test_loader, n_sensor, device, args, logger, experiment_log_dir)

    trainer(model, adaptive_temp, train_loader, val_loader, test_loader, n_sensor, device, args, logger, experiment_log_dir)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # files
    parser.add_argument('--dataset', type=str, default='SWaT')
    parser.add_argument('--data_path', type=str, default='./data/swat')
    parser.add_argument('--device', default='cuda:0', type=str, help='cpu or cuda')
    parser.add_argument('--seed', type=int, default=16, help='Random seed to use.')

    # made parameters
    parser.add_argument('--batch_norm', type=bool, default=False)
    parser.add_argument('--conv_hidden', type=int, default=8)
    parser.add_argument('--hidden_dim', type=int, default=16)
    parser.add_argument('--emb_dim', type=int, default=128)
    parser.add_argument('--out_channels', type=int, default=16)
    parser.add_argument('--input_channels', type=int, default=1)
    parser.add_argument('--dropout_rate', type=float, default=0.15)
    parser.add_argument('--depth', type=int, default=1)
    parser.add_argument('--num_heads', type=int, default=3)

    # training params
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--win_size', type=int, default=60)
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate.')
    parser.add_argument('--dropout', type=float, default=0.1)

    parser.add_argument('--MSASB', type=str2bool, default=True)
    parser.add_argument('--adaptive_filter', type=str2bool, default=True)
    # [Nhóm 5] Cờ cho E4 (ablation). Mặc định = hành vi code gốc.
    parser.add_argument('--global_filter', type=str2bool, default=True,
                        help='False: bỏ nhánh lọc toàn cục của MSASB (complex_weights nhân mọi tần số)')
    parser.add_argument('--fixed_temp', type=float, default=0.0,
                        help='> 0: dùng nhiệt độ cố định tau thay cho AdaptiveTemperature (vd. 0.25); 0 = như code gốc')
    # [Nhóm 5] Cờ cho E5 (Hình 5, bản "single-scale"). Mặc định 6 = code gốc. win_size phải chia hết.
    parser.add_argument('--msasb_heads', type=int, default=6,
                        help='Số head (scale) phổ trong MSASB; 1 = DAMR single-scale')

    # [Nhóm 5] Cờ ghi log, không ảnh hưởng mô hình. Mặc định = hành vi code gốc.
    parser.add_argument('--log_extra', type=str2bool, default=False,
                        help='Lưu điểm test mỗi epoch, checkpoint epoch cuối, ghi CSV chung')
    parser.add_argument('--save_dir', type=str, default='log')
    parser.add_argument('--variant', type=str, default='full', help='Tên biến thể (cột variant trong CSV)')
    parser.add_argument('--results_csv', type=str, default='', help='Đường dẫn CSV chung; rỗng = không ghi')

    args = parser.parse_known_args()[0]
    # [Nhóm 5] E5: MSASB chia trục thời gian thành msasb_heads phần bằng nhau (x.view(B, N, H, D)).
    if args.msasb_heads < 1 or args.win_size % args.msasb_heads:
        parser.error(f"--msasb_heads={args.msasb_heads} phải là ước dương của --win_size={args.win_size}")
    main(args)
