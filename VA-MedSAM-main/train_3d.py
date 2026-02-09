import os
import time
import torch
import torch.optim as optim
import torch.nn as nn 
from tensorboardX import SummaryWriter
import cfg
from func_3d import function_adapter_vis
from conf import settings
from func_3d.utils import get_network, set_log_dir, create_logger
from func_3d.dataset.__init__ import get_dataloader

def main():
    args = cfg.parse_args()

   
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"CUDNN Version: {torch.backends.cudnn.version()}")
    
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot find CUDA! Please reinstall Torch with CUDA support.")

 
    gpu_id = int(args.gpu_device)
    
   
    torch.cuda.set_device(gpu_id)
    GPUdevice = torch.device('cuda', gpu_id)
    
    print(f"=== Running on GPU: {torch.cuda.get_device_name(gpu_id)} (ID: {gpu_id}) ===")
    
  
    net = get_network(args, args.net, use_gpu=args.gpu, gpu_device=GPUdevice, distribution=args.distributed)
    
    net = net.to(GPUdevice)

    if args.pretrain:
        print(f"Loading pretrained weights from: {args.pretrain}")
        
        weights = torch.load(args.pretrain, map_location=GPUdevice)
        net.load_state_dict(weights, strict=False)

    
    backbone_params = []
    header_params = []   
    gamma_params = []    

    for param in net.parameters():
        param.requires_grad = True

    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'gamma' in name:
            gamma_params.append(param)
        elif any(k in name for k in ['adapter', 'fusion', 'mask_decoder', 'memory', 'obj_ptr', 'prompt']):
            header_params.append(param)
        else:
            backbone_params.append(param)

 
    base_lr = 1e-4
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-6, 'weight_decay': 0.01},
        {'params': header_params,   'lr': base_lr, 'weight_decay': 0.01},
        {'params': gamma_params,    'lr': 1e-4, 'weight_decay': 0.0}
    ], lr=base_lr, weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=settings.EPOCH, 
        eta_min=1e-7
    )

   
    if torch.cuda.get_device_properties(GPUdevice).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("=== TF32 Acceleration Enabled for A800 ===")

    args.path_helper = set_log_dir('logs', args.exp_name)
    logger = create_logger(args.path_helper['log_path'])
    logger.info(args)

    nice_train_loader, nice_test_loader = get_dataloader(args)

    checkpoint_path = os.path.join(settings.CHECKPOINT_PATH, args.net, settings.TIME_NOW)
    if not os.path.exists(settings.LOG_DIR):
        os.mkdir(settings.LOG_DIR)
    writer = SummaryWriter(log_dir=os.path.join(settings.LOG_DIR, args.net, settings.TIME_NOW))

    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)
    checkpoint_path = os.path.join(checkpoint_path, '{net}-{epoch}-{type}.pth')
    best_dice = 0.0
    best_epoch = 0
    '''begin training'''
    for epoch in range(settings.EPOCH):
        net.train()
        time_start = time.time()
        
        #
        loss, prompt_loss, non_prompt_loss = function_adapter_vis.train_sam(
            args, net, optimizer, nice_train_loader, epoch
        )
        
        logger.info(f'Train loss: {loss:.4f}, {prompt_loss:.4f}, {non_prompt_loss:.4f} || @ epoch {epoch}.')
        
        
        current_lr = scheduler.get_last_lr()[0] 
        scheduler.step() 
        print(f"Epoch {epoch} finished. LR decay to: {current_lr:.8f}")
        
        time_end = time.time()
        print('time_for_training ', time_end - time_start)

    
        net.eval()
        if epoch % args.val_freq == 0 or epoch == settings.EPOCH-1:
            tol, (eiou, edice) = function_adapter_vis.validation_sam(args, nice_test_loader, epoch, net, writer)
            logger.info(f'Total score: {tol}, IOU: {eiou}, DICE: {edice} || @ epoch {epoch}.')
            
            torch.save({'model': net.state_dict()}, os.path.join(args.path_helper['ckpt_path'], 'latest_epoch.pth'))

            if edice > best_dice:
                best_dice = edice
                best_epoch = epoch
                save_path = os.path.join(args.path_helper['ckpt_path'], 'best_model.pth')
                torch.save({'model': net.state_dict()}, save_path)
                logger.info(f"Epoch: {epoch} | Dice: {best_dice:.4f} (Saved to {save_path})")

    writer.close()
    print(f"Epoch {best_epoch},Dice{best_dice:.4f}")
if __name__ == '__main__':
    main()