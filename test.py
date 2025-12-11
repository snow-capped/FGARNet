# Basic module
from tqdm             import tqdm
from model.parse_args_test import  parse_args
import scipy.io as scio

# Torch and visulization
from torchvision      import transforms
from torch.utils.data import DataLoader

# Metric, loss .etc
from model.utils import *
from model.metric import *
from model.loss import *
from model.load_param_data import  load_dataset, load_param

# Model
from model.FGARNet import FGARNet


class Trainer(object):
    def __init__(self, args):
        torch.cuda.set_device(0)
        # Initial
        self.args  = args
        self.ROC   = ROCMetric(1, args.ROC_thr)
        # self.PD_FA = PD_FA(1,args.ROC_thr)
        self.PD_FA = PD_FA(args.crop_size)
        self.mIoU  = mIoU(1)
        self.save_prefix = '_'.join([args.model, args.dataset])
        nb_filter, num_blocks = load_param(args.channel_size, args.backbone)

        # Read image index from TXT
        dataset_dir = args.root + '/' + args.dataset
        train_img_ids, val_img_ids, test_txt=load_dataset(args.root, args.dataset,args.split_method)
        save_dir = 'result'

        # Preprocess and load data
        input_transform = transforms.Compose([
                          transforms.ToTensor(),
                          transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        testset         = TestSetLoader (dataset_dir,img_id=val_img_ids,base_size=args.base_size, crop_size=args.crop_size, transform=input_transform,suffix=args.suffix)
        self.test_data  = DataLoader(dataset=testset,  batch_size=args.test_batch_size, num_workers=args.workers,drop_last=False)

        # Choose and load model (this paper is finished by one GPU)
        if args.model   == 'FGARNet':
            model       = FGARNet(num_classes=1,input_channels=args.in_channels, num_blocks=num_blocks, nb_filter=nb_filter)
        model           = model.cuda()
        model.apply(weights_init_xavier)
        print("Model Initializing")
        self.model      = model

        # Initialize evaluation metrics
        self.best_recall    = [0,0,0,0,0,0,0,0,0,0,0]
        self.best_precision = [0,0,0,0,0,0,0,0,0,0,0]

        # Load trained model
        # checkpoint        = torch.load('result/' + args.model_dir)
        checkpoint        = torch.load(args.model_dir, map_location='cuda:%d'%int(args.gpus))
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)

        # Test
        self.model.eval()
        tbar = tqdm(self.test_data)
        losses = AverageMeter()
        with torch.no_grad():
            for i, ( data, labels) in enumerate(tbar):
                data = data.cuda()
                labels = labels.cuda()
                pred = self.model(data)
                loss = SoftIoULoss(pred, labels)
                losses.    update(loss.item(), pred.size(0))
                self.ROC.  update(pred, labels)
                self.mIoU. update(pred, labels)
                self.PD_FA.update(pred, labels)

                ture_positive_rate, false_positive_rate, recall, precision= self.ROC.get()
                _, mean_IOU = self.mIoU.get()
            FA, PD = self.PD_FA.get(len(val_img_ids))
            scio.savemat(save_dir + '/' + args.st_model  + '_PD_FA_' + str(255),
                         {'number_record1': FA, 'number_record2': PD})
            print('miou:', mean_IOU, 'PD:', PD, 'FA:', FA)
            save_result_for_test(save_dir, args.st_model,args.epochs, mean_IOU, recall, precision)


def main(args):
    trainer = Trainer(args)

if __name__ == "__main__":
    args = parse_args()
    torch.cuda.set_device(int(args.gpus))
    main(args)





