import numpy as np
from torch.utils.data import Dataset, DataLoader
import os
import torch
try:
    from petrel_client.client import Client
except:
    pass
import io
import pickle
import torch.nn.functional as F



def get_shanghai_multilayer_dataset( split, input_length=10, pred_length=10, data_dir='None', base_freq='6min', height=384, width=384, **kwargs):
    return shanghai_multilayer(split, input_length=input_length, pred_length=pred_length, data_dir=data_dir, base_freq=base_freq, height=height, width=width, **kwargs)



class shanghai_multilayer(Dataset):
    def __init__(self, split, input_length=10, pred_length=20, data_dir='None', base_freq='6min', height=384, width=384, **kwargs):
        super().__init__()
        assert input_length == 10, pred_length==20
        self.input_length = 10 
        self.pred_length = 20 

        self.clips = self._init_file_list(split)
        self.client = Client()
        self.output_size = 461 


        if split == 'train':
            print('train number: {}'.format(len(self.clips)))
        else:
            print('test/val number: {}'.format(len(self.clips)))


    def _init_file_list(self, split):
        if split == 'train':
            txt_path = 'None'
        elif split == 'valid':
            txt_path = 'None'
        
        with open(txt_path, 'rb') as fd:
            clips = pickle.load(fd)
        
        return clips
    
    def __len__(self):
        return len(self.clips)



    def __getitem__(self, index):
        clip = self.clips[index]

        images = []
        for i in range(len(clip)):
            npz_path = clip[i][:-4]

            image = []
            layer_indexs = [4, 7, 10, 13, 16, 19, 22]
            for layer_index in layer_indexs:
                npy_path = '{}_REF_Layer_{}.npy'.format(npz_path, layer_index)
                img_bytes = self.client.get(npy_path)
                img_bytes = io.BytesIO(img_bytes)
                img = np.load(img_bytes)
                img = img[None, :, :]

                image.append(img)
            
            image = np.concatenate(image, axis=0)

            image = image[None, :, :, :]
            images.append(image)


        images = np.concatenate(images, axis=0)
        images = torch.from_numpy(images)

        resized_images = images * (1.0 / 70.0)
        resized_images = torch.clamp(resized_images, min=0., max=1.)

        X = resized_images[:self.input_length]
        Y = resized_images[self.input_length:]
        
        packed_results = dict()
        packed_results['inputs'] = X
        packed_results['data_samples'] = Y

        return packed_results
