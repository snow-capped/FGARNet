from model.utils import *

def parse_args():
    """Training Options for Segmentation Experiments"""
    parser = argparse.ArgumentParser(description='Infrared_Small_Target_Detection_with_Frequency_Guidance_and_Aliasing_Rectification')
    # choose model
    parser.add_argument('--model', type=str, default='FGARNet',
                        help='model name: FGARNet')
    parser.add_argument('--channel_size', type=str, default='three',
                        help='one,  two,  three,  four')
    parser.add_argument('--backbone', type=str, default='resnet_34',
                        help='vgg10, resnet_10,  resnet_18,  resnet_34 ')


    # data and pre-process
    parser.add_argument('--dataset', type=str, default='IRSTD-1k',
                        help='dataset name:  NUDT-SIRST, NUAA-SIRST, IRSTD-1k')
    parser.add_argument('--root', type=str, default='dataset/')
    parser.add_argument('--suffix', type=str, default='.png')
    parser.add_argument('--split_method', type=str, default='')
    parser.add_argument('--workers', type=int, default=4,
                        metavar='N', help='dataloader threads')
    parser.add_argument('--in_channels', type=int, default=3,
                        help='in_channel=3 for pre-process')
    parser.add_argument('--base_size', type=int, default=512,
                        help='base image size')
    parser.add_argument('--crop_size', type=int, default=512,
                        help='crop image size')

    #  hyper params for training
    parser.add_argument('--epochs', type=int, default=1500, metavar='N',
                        help='number of epochs to train (default: 1500)')
    parser.add_argument('--start_epoch', type=int, default=0,
                        metavar='N', help='start epochs (default:0)')
    parser.add_argument('--train_batch_size', type=int, default=4,
                        metavar='N', help='input batch size for \
                        training (default: 4)')
    parser.add_argument('--test_batch_size', type=int, default=8,
                        metavar='N', help='input batch size for \
                        testing (default: 8)')
    parser.add_argument('--min_lr', default=1e-5,
                        type=float, help='minimum learning rate')
    parser.add_argument('--optimizer', type=str, default='Adan',
                        help='Adan, Adam, Adagrad')
    parser.add_argument('--scheduler', default='CosineAnnealingLR',
                        choices=['CosineAnnealingLR', 'ReduceLROnPlateau'])
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001)')
    # cuda and logging
    parser.add_argument('--gpus', '-g', type=str, default='0')


    args = parser.parse_args()
    # make dir for save result
    args.save_dir = make_dir(args.dataset, args.model)
    # save training log
    save_train_log(args, args.save_dir)
    # the parser
    return args