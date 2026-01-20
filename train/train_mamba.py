import os
import time
import argparse
import random
import torch
import numpy as np
from tensorboardX import SummaryWriter

from utils.utils import load_config, save_checkpoint, load_checkpoint
from utils.dataset import get_crohme_dataset
from models.can import CAN
from train.training import train, eval

parser = argparse.ArgumentParser(description='model training')
parser.add_argument('--dataset', default='CROHME', type=str, help='数据集名称')
parser.add_argument('--check', action='store_true', help='测试代码选项')
args = parser.parse_args()

if not args.dataset:
    print('请提供数据集名称')
    exit(-1)

if args.dataset == 'CROHME':
    config_file = 'config.yaml'

"""加载config文件"""
params = load_config(config_file)

"""设置随机种子"""
random.seed(params['seed'])
np.random.seed(params['seed'])
torch.manual_seed(params['seed'])
torch.cuda.manual_seed(params['seed'])

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
params['device'] = device

if args.dataset == 'CROHME':
    train_loader, eval_loader = get_crohme_dataset(params)

model = CAN(params)
now = time.strftime("%Y-%m-%d-%H-%M", time.localtime())
model.name = f'{params["experiment"]}_{now}_decoder-{params["decoder"]["net"]}'

print(model.name)
model = model.to(device)

if args.check:
    writer = None
else:
    writer = SummaryWriter(f'{params["log_dir"]}/{model.name}')

# 🔧 修复：Mamba SSM 参数不使用 weight decay
# 参考：https://github.com/state-spaces/mamba
no_decay_keywords = ['mamba', 'dt_proj', 'A_log', 'D', 'norm', 'bias', 'embedding']
param_groups = [
    {
        'params': [p for n, p in model.named_parameters()
                   if not any(nd in n for nd in no_decay_keywords) and p.requires_grad],
        'weight_decay': float(params['weight_decay'])
    },
    {
        'params': [p for n, p in model.named_parameters()
                   if any(nd in n for nd in no_decay_keywords) and p.requires_grad],
        'weight_decay': 0.0  # SSM 参数不用 decay
    }
]
print(f'参数分组: {len(param_groups[0]["params"])} 参数用 weight_decay, {len(param_groups[1]["params"])} 参数不用')
optimizer = getattr(torch.optim, params['optimizer'])(param_groups, lr=float(params['lr']),
                                                      eps=float(params['eps']))

if params['finetune']:
    print('加载预训练模型权重')
    print(f'预训练权重路径: {params["checkpoint"]}')
    load_checkpoint(model, optimizer, params['checkpoint'])

    # 从checkpoint文件名中提取epoch和ExpRate信息
    import re
    ckpt_name = os.path.basename(params['checkpoint'])
    # 文件名格式: CAN_xxx_WordRate-0.7535_ExpRate-0.0994_23.pth
    epoch_match = re.search(r'_(\d+)\.pth$', ckpt_name)
    exprate_match = re.search(r'ExpRate-([\d.]+)', ckpt_name)

    if epoch_match and exprate_match:
        init_epoch = int(epoch_match.group(1))
        min_score = float(exprate_match.group(1))
        print(f'从 Epoch {init_epoch} 继续训练，当前最佳 ExpRate: {min_score:.4f}')
    else:
        print('⚠️ 无法从文件名解析epoch信息，从头开始训练')
        init_epoch = 0
        min_score = 0
else:
    init_epoch = 0
    min_score = 0

if not args.check:
    if not os.path.exists(os.path.join(params['checkpoint_dir'], model.name)):
        os.makedirs(os.path.join(params['checkpoint_dir'], model.name), exist_ok=True)
    os.system(f'copy {config_file} {os.path.join(params["checkpoint_dir"], model.name, model.name)}.yaml')

"""在CROHME上训练"""
if args.dataset == 'CROHME':
    for epoch in range(init_epoch, params['epochs']):
        train_loss, train_word_score, train_exprate = train(params, model, optimizer, epoch, train_loader, writer=writer)

        if epoch >= params['valid_start']:
            eval_loss, eval_word_score, eval_exprate = eval(params, model, epoch, eval_loader, writer=writer)
            print(f'Epoch: {epoch+1} loss: {eval_loss:.4f} word score: {eval_word_score:.4f} ExpRate: {eval_exprate:.4f}')
            if eval_exprate > min_score and not args.check and epoch >= params['save_start']:
                min_score = eval_exprate
                save_checkpoint(model, optimizer, eval_word_score, eval_exprate, epoch+1,
                                optimizer_save=params['optimizer_save'], path=params['checkpoint_dir'])
