import torch
from torchvision import transforms
from PIL import Image
from model.FGARNet import FGARNet

print(torch.cuda.device_count())
# torch.cuda.set_device(0)
input_transform = transforms.Compose([
                          transforms.ToTensor(),
                          transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

input = Image.open('dataset/IRSTD-1k/images/XDU86.png').convert('RGB')
input = input_transform(input).cuda()

model = FGARNet(num_classes=1, num_blocks=[3, 4, 6, 3], nb_filter=[16, 32, 64, 128, 256], input_channels=3)
model = model.cuda()

model.load_state_dict(torch.load('weights/IRSTD-1k_best.tar', map_location='cuda:0')['state_dict'], strict=True)


print(model)
