import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from monai.losses import DiceLoss, FocalLoss
from tqdm import tqdm

import cfg
from conf import settings
from func_3d.utils import eval_seg

args = cfg.parse_args()

class CombinedLoss(nn.Module):
    def __init__(self, weight_dice=1.0, weight_bce=1.0):
        super(CombinedLoss, self).__init__()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce
        
      
        self.dice_loss = DiceLoss(sigmoid=True, batch=True)
        
        
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        dice = self.dice_loss(inputs, targets)
        
        bce = self.bce_loss(inputs, targets)
        
        
        return self.weight_dice * dice + self.weight_bce * bce
    


GPUdevice = torch.device('cuda', args.gpu_device)
pos_weight = torch.ones([1]).cuda(device=GPUdevice)*2
criterion_G = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
paper_loss = CombinedLoss(weight_dice=1.0, weight_bce=1.0)
paper_loss = paper_loss.to(GPUdevice)
seed = torch.randint(1,11,(1,7))

torch.backends.cudnn.benchmark = True
scaler = torch.cuda.amp.GradScaler()
max_iterations = settings.EPOCH
dice_val_best = 0.0
global_step_best = 0
epoch_loss_values = []
metric_values = []


def train_sam(args, net: nn.Module, optimizer, train_loader, epoch):
    
    hard = 0
    epoch_loss = 0
    epoch_prompt_loss = 0
    epoch_non_prompt_loss = 0
    
    net.train()
    
    video_length = args.video_length
    GPUdevice = torch.device('cuda:' + str(args.gpu_device))
    prompt = args.prompt
    prompt_freq = args.prompt_freq

    lossfunc = CombinedLoss(weight_dice=1.0, weight_bce=1.0)


    with tqdm(total=len(train_loader), desc=f'Epoch {epoch}', unit='img') as pbar:
        for pack in train_loader:
            if optimizer is not None:
                optimizer.zero_grad()
                
            torch.cuda.empty_cache()
            
            imgs_tensor = pack['image']
            mask_dict = pack['label']
            if prompt == 'click':
                pt_dict = pack['pt']
                point_labels_dict = pack['p_label']
            elif prompt == 'bbox':
                bbox_dict = pack['bbox']
            
            imgs_tensor = imgs_tensor.squeeze(0)
            imgs_tensor = imgs_tensor.to(dtype=torch.float32, device=GPUdevice)
            
            train_state = net.train_init_state(imgs_tensor=imgs_tensor)
            
            prompt_frame_id = list(range(0, video_length, prompt_freq))
            obj_list = []
            for id in prompt_frame_id:
                obj_list += list(mask_dict[id].keys())
            obj_list = list(set(obj_list))
            
            if len(obj_list) == 0:
                continue

           
            with torch.amp.autocast('cuda'): 
                
                for id in prompt_frame_id:
                    for ann_obj_id in obj_list:
                        try:
                            if prompt == 'click':
                                points = pt_dict[id][ann_obj_id].to(device=GPUdevice)
                                labels = point_labels_dict[id][ann_obj_id].to(device=GPUdevice)
                                _, _, _ = net.train_add_new_points(
                                    inference_state=train_state,
                                    frame_idx=id,
                                    obj_id=ann_obj_id,
                                    points=points,
                                    labels=labels,
                                    clear_old_points=False,
                                )
                            elif prompt == 'bbox':
                                bbox = bbox_dict[id][ann_obj_id]
                                _, _, _ = net.train_add_new_bbox(
                                    inference_state=train_state,
                                    frame_idx=id,
                                    obj_id=ann_obj_id,
                                    bbox=bbox.to(device=GPUdevice),
                                    clear_old_points=False,
                                )
                        except KeyError:
                            _, _, _ = net.train_add_new_mask(
                                inference_state=train_state,
                                frame_idx=id,
                                obj_id=ann_obj_id,
                                mask = torch.zeros(imgs_tensor.shape[2:]).to(device=GPUdevice),
                            )
                
                video_segments = {} 
                for out_frame_idx, out_obj_ids, out_mask_logits in net.train_propagate_in_video(train_state, start_frame_idx=0):
                    video_segments[out_frame_idx] = {
                        out_obj_id: out_mask_logits[i]
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }

                loss_val = 0        
                non_prompt_loss = 0 
                prompt_loss = 0     
                
                for id in range(video_length):
                    for ann_obj_id in obj_list:
                        pred = video_segments[id][ann_obj_id]
                        pred = pred.unsqueeze(0)
                        
                        try:
                            mask = mask_dict[id][ann_obj_id].to(dtype=torch.float32, device=GPUdevice)
                        except KeyError:
                            mask = torch.zeros_like(pred).to(device=GPUdevice)

                        obj_loss = lossfunc(pred, mask)
                        loss_val += obj_loss.item()
                        
                        if id in prompt_frame_id:
                            prompt_loss += obj_loss
                        else:
                            non_prompt_loss += obj_loss
                loss_val = loss_val / video_length / len(obj_list)
                prompt_loss = prompt_loss / len(prompt_frame_id) / len(obj_list)
                
                if prompt_freq > 1 and isinstance(non_prompt_loss, torch.Tensor):
                    non_prompt_loss = non_prompt_loss / (video_length - len(prompt_frame_id)) / len(obj_list)
                
                pbar.set_postfix(**{'loss': loss_val})
                epoch_loss += loss_val
                epoch_prompt_loss += prompt_loss.item()
                if isinstance(non_prompt_loss, torch.Tensor):
                    epoch_non_prompt_loss += non_prompt_loss.item()

                total_loss_tensor = prompt_loss
                if prompt_freq > 1 and isinstance(non_prompt_loss, torch.Tensor):
                    total_loss_tensor = total_loss_tensor + non_prompt_loss
                
                if optimizer is not None:
                    total_loss_tensor.backward()
                    
                    nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                    
                 
                    optimizer.step()
                
             
                net.reset_state(train_state)

            pbar.update()

    return epoch_loss / len(train_loader), epoch_prompt_loss / len(train_loader), epoch_non_prompt_loss / len(train_loader)


def validation_sam(args, val_loader, epoch, net: nn.Module, clean_dir=True):
    # eval mode
    net.eval()

    n_val = len(val_loader)  # the number of batch
    mix_res = (0,)*1*2
    tot = 0
    threshold = (0.1, 0.3, 0.5, 0.7, 0.9)
    prompt_freq = args.prompt_freq

    lossfunc = criterion_G
    prompt = args.prompt

    import csv
    from collections import defaultdict
    import os
    
   
    class_dice_values = defaultdict(list) 
    class_iou_values = defaultdict(list)   
    class_counts = defaultdict(int)       
    class_frame_counts = defaultdict(int)  
    

    if args.vis:
        os.makedirs(f'./temp/AMOS_adapter/epoch_{epoch}', exist_ok=True)
    
 
    csv_path = f'./temp/AMOS_adapter/epoch_{epoch}/class_metrics.csv'
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    with tqdm(total=n_val, desc='Validation round', unit='batch', leave=False) as pbar:
        for pack_idx, pack in enumerate(val_loader):
            imgs_tensor = pack['image']
            mask_dict = pack['label']
            if prompt == 'click':
                pt_dict = pack['pt']
                point_labels_dict = pack['p_label']
            elif prompt == 'bbox':
                bbox_dict = pack['bbox']
            if len(imgs_tensor.size()) == 5:
                imgs_tensor = imgs_tensor.squeeze(0)
            frame_id = list(range(imgs_tensor.size(0)))
            
            train_state = net.val_init_state(imgs_tensor=imgs_tensor)
            prompt_frame_id = list(range(0, len(frame_id), prompt_freq))
            obj_list = []
            for id in frame_id:
                obj_list += list(mask_dict[id].keys())
            obj_list = list(set(obj_list))
            if len(obj_list) == 0:
                continue

            name = pack['image_meta_dict']['filename_or_obj']

            with torch.no_grad():
                for id in prompt_frame_id:
                    for ann_obj_id in obj_list:
                        try:
                            if prompt == 'click':
                                points = pt_dict[id][ann_obj_id].to(device=GPUdevice)
                                labels = point_labels_dict[id][ann_obj_id].to(device=GPUdevice)
                                _, _, _ = net.train_add_new_points(
                                    inference_state=train_state,
                                    frame_idx=id,
                                    obj_id=ann_obj_id,
                                    points=points,
                                    labels=labels,
                                    clear_old_points=False,
                                )
                            elif prompt == 'bbox':
                                bbox = bbox_dict[id][ann_obj_id]
                                _, _, _ = net.train_add_new_bbox(
                                    inference_state=train_state,
                                    frame_idx=id,
                                    obj_id=ann_obj_id,
                                    bbox=bbox.to(device=GPUdevice),
                                    clear_old_points=False,
                                )
                        except KeyError:
                            _, _, _ = net.train_add_new_mask(
                                inference_state=train_state,
                                frame_idx=id,
                                obj_id=ann_obj_id,
                                mask = torch.zeros(imgs_tensor.shape[2:]).to(device=GPUdevice),
                            )
                video_segments = {}  # video_segments contains the per-frame segmentation results
            
                for out_frame_idx, out_obj_ids, out_mask_logits in net.propagate_in_video(train_state, start_frame_idx=0):
                    video_segments[out_frame_idx] = {
                        out_obj_id: out_mask_logits[i]
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }

                loss = 0
                pred_iou = 0
                pred_dice = 0
                
          
                sample_class_dice = defaultdict(list)
                sample_class_iou = defaultdict(list)
                
                total_num = 0
                for id in frame_id:
                    for ann_obj_id in obj_list:
                        if ann_obj_id not in video_segments.get(id, {}):
                            continue
                            
                        pred = video_segments[id][ann_obj_id]
                        pred = pred.unsqueeze(0)
                        try:
                            mask = mask_dict[id][ann_obj_id].to(dtype = torch.float32, device = GPUdevice)
                        except KeyError:
                            mask = torch.zeros_like(pred).to(device=GPUdevice)
                        
                        
                        temp = eval_seg(pred, mask, threshold)
                        iou_val = temp[0]
                        dice_val = temp[1]
                        
                       
                        sample_class_dice[ann_obj_id].append(dice_val)
                        sample_class_iou[ann_obj_id].append(iou_val)
                        
                        if args.vis:
                            os.makedirs(f'./temp/AMOS_adapter/epoch_{epoch}/{name[0]}/{id}', exist_ok=True)
                            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
                            
                            
                            ax[0].imshow(imgs_tensor[id, :, :, :].cpu().permute(1, 2, 0).numpy().astype(int))
                            ax[0].set_title(f'Frame {id} - Object {ann_obj_id}')
                            ax[0].axis('off')
                            
                            
                            ax[1].imshow(pred[0, 0, :, :].cpu().numpy() > 0.5, cmap='gray')
                            ax[1].set_title(f'Prediction (Dice: {dice_val:.3f})')
                            ax[1].axis('off')
                            
                            
                            ax[2].imshow(mask[0, 0, :, :].cpu().numpy(), cmap='gray')
                            ax[2].set_title('Ground Truth')
                            ax[2].axis('off')
                            
                            plt.tight_layout()
                            plt.savefig(f'./temp/AMOS_adapter/epoch_{epoch}/{name[0]}/{id}/{ann_obj_id}.png', 
                                      bbox_inches='tight', pad_inches=0, dpi=100)
                            plt.close()
                            
                        loss += lossfunc(pred, mask)
                        pred_iou += iou_val
                        pred_dice += dice_val
                        total_num += 1

                for obj_id in sample_class_dice:
                    if sample_class_dice[obj_id]:  # 确保列表不为空
                        avg_dice = sum(sample_class_dice[obj_id]) / len(sample_class_dice[obj_id])
                        avg_iou = sum(sample_class_iou[obj_id]) / len(sample_class_iou[obj_id])
                        
                      
                        class_dice_values[obj_id].append(avg_dice)
                        class_iou_values[obj_id].append(avg_iou)
                        class_counts[obj_id] += 1
                        class_frame_counts[obj_id] += len(sample_class_dice[obj_id])
                
               
                if total_num > 0:
                    loss = loss / total_num
                    temp = (pred_iou / total_num, pred_dice / total_num)
                    tot += loss
                    mix_res = tuple([sum(a) for a in zip(mix_res, temp)])
                

                print(f"\nSample {name[0]} - Class-wise metrics:")
                for obj_id in sorted(sample_class_dice.keys()):
                    if sample_class_dice[obj_id]:
                        avg_dice = sum(sample_class_dice[obj_id]) / len(sample_class_dice[obj_id])
                        avg_iou = sum(sample_class_iou[obj_id]) / len(sample_class_iou[obj_id])
                        print(f"  Class {obj_id}: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}, Frames={len(sample_class_dice[obj_id])}")

            net.reset_state(train_state)
            pbar.update()
            
            if pack_idx % 5 == 0 or pack_idx == n_val - 1:
                with open(csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Class_ID', 'Avg_Dice', 'Avg_IoU', 'Sample_Count', 'Frame_Count'])
                    for obj_id in sorted(class_dice_values.keys()):
                        if class_dice_values[obj_id]:
                            avg_dice = sum(class_dice_values[obj_id]) / len(class_dice_values[obj_id])
                            avg_iou = sum(class_iou_values[obj_id]) / len(class_iou_values[obj_id])
                            writer.writerow([obj_id, f"{avg_dice:.4f}", f"{avg_iou:.4f}", 
                                           class_counts[obj_id], class_frame_counts[obj_id]])


    print(f"\n=== Global Class-wise Metrics (Epoch {epoch}) ===")
    for obj_id in sorted(class_dice_values.keys()):
        if class_dice_values[obj_id]:
            avg_dice = sum(class_dice_values[obj_id]) / len(class_dice_values[obj_id])
            avg_iou = sum(class_iou_values[obj_id]) / len(class_iou_values[obj_id])
            print(f"Class {obj_id}: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}, "
                  f"Samples={class_counts[obj_id]}, Frames={class_frame_counts[obj_id]}")

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Class_ID', 'Avg_Dice', 'Avg_IoU', 'Sample_Count', 'Frame_Count'])
        for obj_id in sorted(class_dice_values.keys()):
            if class_dice_values[obj_id]:
                avg_dice = sum(class_dice_values[obj_id]) / len(class_dice_values[obj_id])
                avg_iou = sum(class_iou_values[obj_id]) / len(class_iou_values[obj_id])
                writer.writerow([obj_id, f"{avg_dice:.4f}", f"{avg_iou:.4f}", 
                               class_counts[obj_id], class_frame_counts[obj_id]])
    
    print(f"Class metrics saved to: {csv_path}")

    return tot / n_val, tuple([a/n_val for a in mix_res])



