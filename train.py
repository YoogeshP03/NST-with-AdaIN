import argparse
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from utils.utils import *
from utils.models import *
from tqdm import tqdm

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--content_dir', type=str, default='/Users/yogeshpatil/Desktop/Studies/AI_ML_course/Major Projects/NST with AdaIN/content_data', help='Location of content dataset')

    parser.add_argument('--style_dir', type=str, default='/Users/yogeshpatil/Desktop/Studies/AI_ML_course/Major Projects/NST with AdaIN/style_data', help='Location of style dataset')

    parser.add_argument('--vgg', type=str, default='/Users/yogeshpatil/Desktop/Studies/AI_ML_course/Major Projects/NST with AdaIN/vgg_normalized.pth', help='Location of pre-trained vgg model')

    parser.add_argument('--experiment', type=str, default='experiment_1', help='Name of the experiment')

    parser.add_argument('--final_size', type=int, default=512, help='Final size of the image')
    parser.add_argument('--content_size', type=int, default=512, help='Size of the content image')
    parser.add_argument('--style_size', type=int, default=512, help='Size of the style image')
    parser.add_argument('--batch_size', type=int, default=4, help='Number of images per batch')
    parser.add_argument('--crop', action='store_true',default=True, help='Whether to crop the image')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lr_decay', type=float, default=5e-5, help='Learning rate decay')

    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs to train the model')
    


    return parser.parse_args()




def main():
    args = parse_arguments()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path('experiment') / args.experiment
    save_dir.mkdir(exist_ok=True, parents=True)

    #Save argument values
    with open(save_dir / 'args.txt', 'w') as args_file:
        for key, value in vars(args).items():
            args_file.write(f'{key}: {value}\n')
    
    content_transform = get_transform(args.content_size, args.crop, args.final_size)
    style_transform = get_transform(args.style_size, args.crop, args.final_size)
    
    content_dataset = ImageFolderDataset(args.content_dir, content_transform)
    style_dateset = ImageFolderDataset(args.style_dir, style_transform)

    content_dataloader = DataLoader(content_dataset,
                                    batch_size=args.batch_size,
                                    shuffle = True,
                                    pin_memory=True,
                                    drop_last=True)
    style_dataloader = DataLoader(style_dateset,
                                  batch_size=args.batch_size,
                                  shuffle=True,
                                  pin_memory=True,
                                  drop_last=True)
    
    print('Number of batches in content dataset: ', len(content_dataloader))
    print('Number of batches in style dataset: ', len(style_dataloader))


    encoder = VGGEncoder(args.vgg).to(device)
    decoder = Decoder().to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)   
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: 1.0/(1.0 + args.lr_decay * epoch)
    )

    print('Training started...')
    mse_loss = torch.nn.MSELoss()

    running_loss = None
    running_closs = None
    running_sloss = None

    decoder.eval()
    for epoch in range(args.epochs):
        progress_bar = tqdm(zip(content_dataloader, style_dataloader), total=min(len(content_dataloader), len(style_dataloader)))

        for content_batch, style_batch in progress_bar:
            content_batch = content_batch.to(device)
            style_batch = style_batch.to(device)

            c_feats = encoder(content_batch)
            s_feats = encoder(style_batch)

            t = adaptive_instance_normalization(c_feats[-1], s_feats[-1])

            g = decoder(t)


if __name__ == '__main__':
    main()