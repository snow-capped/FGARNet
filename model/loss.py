import torch.nn as nn
import numpy as np
import  torch

class SLSIoULoss(nn.Module):
    def __init__(self):
        super(SLSIoULoss, self).__init__()


    def forward(self, pred, target,warm_epoch, epoch, layer=0):
        pred = torch.sigmoid(pred)
        smooth = 0.0001

        intersection = pred * target

        intersection_sum = torch.sum(intersection, dim=(1,2,3))
        pred_sum = torch.sum(pred, dim=(1,2,3))
        target_sum = torch.sum(target, dim=(1,2,3))
        
        dis = torch.pow((pred_sum-target_sum)/2, 2)
        
        if epoch>warm_epoch:       
            alpha = (torch.min(pred_sum, target_sum) + dis + smooth) / (torch.max(pred_sum, target_sum) + dis + smooth)    
            loss = (alpha) * (intersection_sum + smooth) / \
                (pred_sum + target_sum - intersection_sum + smooth)
            
            lloss = ShapeLoss(pred, target)
            loss = 1 - loss.mean() + lloss

        else:
            loss = (intersection_sum + smooth) / \
                (pred_sum + target_sum - intersection_sum + smooth)
            
            loss = 1 - loss.mean()
        return loss
    
def ShapeLoss(pred, target):
        loss = torch.tensor(0.0, requires_grad=True).to('cuda')
        patch_size = pred.shape[0]
        smooth = 0.001
        for i in range(patch_size):
         
            _, pred_x, pred_y = torch.where(pred[i]>0)
            _, target_x, target_y = torch.where(target[i]>0)


            pred_centerx = torch.sum(pred_x) / pred_x.shape[0]
            pred_centery = torch.sum(pred_y) / pred_y.shape[0]

            target_centerx = torch.sum(target_x) / target_x.shape[0]
            target_centery = torch.sum(target_y) / target_y.shape[0]

            angle_loss = (4 / (torch.pi**2) ) * (torch.square(torch.arctan((pred_centery + smooth) / (pred_centerx + smooth)) 
                                                            - torch.arctan((target_centery + smooth) / (target_centerx + smooth))))

            pred_length = torch.sqrt(torch.pow(pred_centerx, 2) + torch.pow(pred_centery, 2))
            target_length = torch.sqrt(torch.pow(target_centerx, 2) + torch.pow(target_centery, 2))
            
            length_loss = (torch.min(pred_length, target_length) + smooth) / (torch.max(pred_length, target_length) + smooth)
            loss += (1 - length_loss.long() + angle_loss.long()) / patch_size

        return loss

def SoftIoULoss( pred, target):
        # Old One
        pred = torch.sigmoid(pred)
        smooth = 1

        # print("pred.shape: ", pred.shape)
        # print("target.shape: ", target.shape)

        intersection = pred * target
        loss = (intersection.sum() + smooth) / (pred.sum() + target.sum() -intersection.sum() + smooth)

        # loss = (intersection.sum(axis=(1, 2, 3)) + smooth) / \
        #        (pred.sum(axis=(1, 2, 3)) + target.sum(axis=(1, 2, 3))
        #         - intersection.sum(axis=(1, 2, 3)) + smooth)

        loss = 1 - loss.mean()
        # loss = (1 - loss).mean()

        return loss

def average_coordinates_of_ones(x):
    B,C,H,W = x.shape
    avg_coords = []

    # 对每个组进行操作
    for b in range(B):
        # 提取当前组的（1, 1, H, W）张量
        group = x[b, 0]
        
        # 找到当前组中所有非零元素的索引
        nonzero_indices = torch.nonzero(group)
        
        # 分别提取出H和W维度的坐标
        H_indices, W_indices = nonzero_indices[:, 0], nonzero_indices[:, 1]
        
        # 计算坐标总和
        sum_H = torch.sum(H_indices)
        sum_W = torch.sum(W_indices)
        
        # 计算非零元素的数量
        num_nonzero = H_indices.size(0)
        
        # 计算平均坐标
        avg_H = sum_H / num_nonzero if num_nonzero > 0 else 0
        avg_W = sum_W / num_nonzero if num_nonzero > 0 else 0
        
        # 将当前组的平均坐标添加到列表中
        avg_coords.append(torch.tensor([avg_H, avg_W]))

    # 将列表中的坐标合并成一个（B, 2）形状的张量
    avg_coords_tensor = torch.stack(avg_coords)

    return avg_coords_tensor

# def LocationLoss(pred, target):
#     pred_list = []
#     target_list = []
#     predits  = np.array((pred > 0).cpu()).astype('int64')
#     predits  = np.reshape (predits,  (256,256))
#     labelss = np.array((target).cpu()).astype('int64') # P
#     labelss = np.reshape (labelss , (256,256))
#     for i in range(predits[1]):
#         mask = torch.tensor(predits[0] == (i+1), dtype=torch.float32)
#         pred_list = average_coordinates_of_ones(mask)
#     for i in range(labelss[1]):
#         mask = torch.tensor(labelss[0] == (i+1), dtype=torch.float32)
#         target_list = average_coordinates_of_ones(mask)
#     for pred_ord in pred_list:
#         for target_ord in target_list:
#             if 

def LocationLoss(pred, target):
    predicts = torch.tensor(pred > 0)
    p = average_coordinates_of_ones(predicts)
    t = average_coordinates_of_ones(target)
    yp, xp = p[:, 0], p[:, 1]
    yt, xt = t[:, 0], t[:, 1]
    dp, thetap = (xp**2 + yp**2) ** 0.5, torch.arctan(yp/(xp+1e-5))
    dt, thetat = (xt**2 + yt**2) ** 0.5, torch.arctan(yt/(xt+1e-5))
    loss = (1 - torch.min(dp, dt)/(torch.max(dp, dt)+1e-5)) + 4/torch.tensor(np.pi, dtype=torch.float32)*(thetap - thetat)**2
    return torch.mean(loss)
     
class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class InforLoss(nn.Module):
    def __init__(self, size=16, channels=256):
        super(InforLoss, self).__init__()
        self.merge_low = nn.Conv2d(channels, 1, 1)
        self.merge_low.weight = nn.Parameter(torch.tensor([1./channels], dtype=torch.float32)[None,None,None,:].expand(1,channels,1,1))
        self.merge_high = nn.Conv2d(channels//2, 1, 1)
        self.merge_high.weight = nn.Parameter(torch.tensor([2./channels], dtype=torch.float32)[None,None,None,:].expand(1,channels//2,1,1))
        self.conv = nn.Conv2d(1, 1, 3, 1, 1)
        self.conv.weight = nn.Parameter(torch.tensor([[1, 1, 1] for _ in range(3)], dtype=torch.float32)[None,None,:,:])
        self.conv.bias = nn.Parameter(torch.tensor([0.], dtype=torch.float32))
        self.pool_high = nn.AdaptiveMaxPool2d((size*2, size*2))
        self.pool_low = nn.AdaptiveMaxPool2d((size, size))

    def forward(self, low, high, mask):
        e = 1e-5
        low, high = self.merge_low(low), self.merge_high(high)
        mask_pooled = self.conv(self.pool_low(mask))
        mask_pooledx2 = self.pool_high(mask_pooled)
        low, high = low * mask_pooled, high * mask_pooledx2
        low_infor, high_infor = -torch.sum(low * torch.log(low + e)) / torch.sum(mask_pooled), \
            -torch.sum(high * torch.log(high + e)) / torch.sum(mask_pooledx2)
        return max(low_infor - high_infor, torch.tensor(0., dtype=torch.float32)), low_infor - high_infor