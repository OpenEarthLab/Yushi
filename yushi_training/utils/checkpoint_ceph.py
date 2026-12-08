
try:
    from petrel_client.client import Client
except:
    pass
import numpy as np
import io
import torch
import os

class checkpoint_ceph(object):
    def __init__(self, conf_path="None", checkpoint_dir="None") -> None:
        self.client = Client(conf_path=conf_path)
        self.checkpoint_dir = checkpoint_dir

    def load_checkpoint(self, url):
        url = os.path.join(self.checkpoint_dir, url)
        if not self.client.contains(url):
            return None
        with io.BytesIO(self.client.get(url, update_cache=True)) as f:
            checkpoint_data = torch.load(f, map_location=torch.device('cpu')) 
        return checkpoint_data
    

    
    def save_checkpoint(self, url, data):
        url = os.path.join(self.checkpoint_dir, url)
        # url = self.checkpoint_dir + "/" + url
        with io.BytesIO() as f:
            torch.save(data, f)
            f.seek(0)
            self.client.put(url, f)

