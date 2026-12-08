"""
Configuration builder.

Authors: Hongjie Fang.
"""
import os
# from torch.utils.data.distributed import DistributedSampler
from utils.misc import  dictToObj, is_dist_avail_and_initialized
from timm.scheduler import create_scheduler
import numpy as np
from megatron_utils import mpu




# logging.setLoggerClass(ColoredLogger)
# logger = logging.getLogger(__name__)


class ConfigBuilder(object):
    """
    Configuration Builder.

    Features includes:
        
        - build model from configuration;
        
        - build optimizer from configuration;
        
        - build learning rate scheduler from configuration;
        
        - build dataset & dataloader from configuration;
        
        - build statistics directory from configuration;
        
        - build criterion from configuration;

        - build metrics from configuration;
        
        - fetch training parameters (e.g., max_epoch, multigpu) from configuration.

        - fetch inferencer parameters (e.g., inference image size, inference checkpoint path, inference min depth and max depth, etc.)
    """
    def __init__(self, **params):
        """
        Set the default configuration for the configuration builder.

        Parameters
        ----------
        
        params: the configuration parameters.
        """
        super(ConfigBuilder, self).__init__()
        self.model_params = params.get('model', {})
        # self.optimizer_params = params.get('optimizer', {})
        # self.lr_scheduler_params = params.get('lr_scheduler', {})
        self.dataset_params = params.get('dataset', {'data_dir': 'data'})
        self.sampler_params = params.get('sampler', {})
        self.dataloader_params = params.get('dataloader', {})
        self.trainer_params = params.get('trainer', {})

        self.logger = params.get('logger', None)
    
    def get_model(self, model_params = None):
        """
        Get the model from configuration.

        Parameters
        ----------
        
        model_params: dict, optional, default: None. If model_params is provided, then use the parameters specified in the model_params to build the model. Otherwise, the model parameters in the self.params will be used to build the model.
        
        Returns
        -------
        
        A model, which is usually a torch.nn.Module object.
        """

        if model_params is None:
            model_params = self.model_params
        type = model_params.get('type', 'VQGAN')
        params = model_params.get('params', {})
        if type == 'non_ar_model':
            from models.non_ar_model import non_ar_model
            model = non_ar_model(self.logger, **params)
        else:
            raise NotImplementedError('Invalid model type.')
        return model
    

    
    def get_dataset(self, dataset_params = None, split = 'train'):
        """
        Get the dataset from configuration.

        Parameters
        ----------
        
        dataset_params: dict, optional, default: None. If dataset_params is provided, then use the parameters specified in the dataset_params to build the dataset. Otherwise, the dataset parameters in the self.params will be used to build the dataset;
        
        split: str in ['train', 'test'], optional, default: 'train', the splitted dataset.

        Returns
        -------
        
        A torch.utils.data.Dataset item.
        """
        if dataset_params is None:
            dataset_params = self.dataset_params
        dataset_params = dataset_params.get(split, None)
        if dataset_params is None:
            return None
        if type(dataset_params) == dict:
            dataset_type = str.lower(dataset_params.get('type', 'fourcastceph'))
            if dataset_type == 'shanghai_multilayer':
                from datasets.shanghai_multilayer import get_shanghai_multilayer_dataset
                dataset = get_shanghai_multilayer_dataset(split, **dataset_params)
            else:
                raise NotImplementedError('Invalid dataset type: {}.'.format(dataset_type))
        else:
            raise AttributeError('Invalid dataset format.')
        return dataset
    
    def get_sampler(self, dataset, split = 'train', **kwargs):
        from utils.distributedsample import DistributedSampler
        if split == 'train':
            shuffle = True
        else:
            shuffle = False

        # rank = get_rank()
        # num_gpus = get_world_size()
        if is_dist_avail_and_initialized():
            rank = mpu.get_data_parallel_rank()
            num_gpus = mpu.get_data_parallel_world_size()
        else:
            rank = 0
            num_gpus = 1
        sampler_type = kwargs.get('type', 'DistributedSampler')
        if sampler_type == 'DistributedSampler' or split != 'train':
            sampler = DistributedSampler(dataset, rank=rank, shuffle=shuffle, num_replicas=num_gpus, seed=0)
        else: 
            raise NotImplementedError(f'Invalid sampler type: {sampler_type}.')

        return sampler
   

    def get_dataloader(self, dataset_params = None, split = 'train', batch_size = None, dataloader_params = None, sampler_params = None):
        """
        Get the dataloader from configuration.

        Parameters
        ----------
        
        dataset_params: dict, optional, default: None. If dataset_params is provided, then use the parameters specified in the dataset_params to build the dataset. Otherwise, the dataset parameters in the self.params will be used to build the dataset;
        
        split: str in ['train', 'test'], optional, default: 'train', the splitted dataset;
        
        batch_size: int, optional, default: None. If batch_size is None, then the batch size parameter in the self.params will be used to represent the batch size (If still not specified, default: 4);
        
        dataloader_params: dict, optional, default: None. If dataloader_params is provided, then use the parameters specified in the dataloader_params to get the dataloader. Otherwise, the dataloader parameters in the self.params will be used to get the dataloader.

        Returns
        -------
        
        A torch.utils.data.DataLoader item.
        """

        if is_dist_avail_and_initialized() and mpu.get_tensor_model_parallel_rank() > 0:
            return None
        try:
            from petrel_client.utils.data import DataLoader
        except:
            from torch.utils.data import DataLoader
    
        if batch_size is None:
            if split == 'train':
                batch_size = self.trainer_params.get('batch_size', 32)
            elif split == 'valid':
                batch_size = self.trainer_params.get('valid_batch_size', 32)
            else:
                batch_size = self.trainer_params.get('test_batch_size', 32)
        if dataloader_params is None:
            dataloader_params = self.dataloader_params
        dataset = self.get_dataset(dataset_params, split)
        if dataset is None:
            return None
        if sampler_params == None:
            sampler_params = self.sampler_params
        sampler = self.get_sampler(dataset, split, **sampler_params)
        return DataLoader(
            dataset,
            batch_size = batch_size,
            sampler=sampler,
            **dataloader_params
        )

    def get_max_epoch(self, trainer_params = None):
        """
        Get the max epoch from configuration.

        Parameters
        ----------
        
        trainer_params: dict, optional, default: None. If trainer_params is provided, then use the parameters specified in the trainer_params to get the maximum epoch. Otherwise, the trainer parameters in the self.params will be used to get the maximum epoch.

        Returns
        -------
        
        An integer, which is the max epoch (default: 40).
        """
        if trainer_params is None:
            trainer_params = self.trainer_params
        return trainer_params.get('max_epoch', 40)
    
    def get_max_step(self, trainer_params=None):
        """
        Get the max steps from configuration.

        Parameters
        ----------
        
        trainer_params: dict, optional, default: None. If trainer_params is provided, then use the parameters specified in the trainer_params to get the maximum steps. Otherwise, the trainer parameters in the self.params will be used to get the maximum steps.

        Returns
        -------
        
        An integer, which is the max steps (default: 40).
        """
        if trainer_params is None:
            trainer_params = self.trainer_params
        return trainer_params.get('max_step', 50000)
    

    



def get_optimizer(model, optimizer_params = None, resume = False, resume_lr = None):
    """
    Get the optimizer from configuration.
    
    Parameters
    ----------
    
    model: a torch.nn.Module object, the model.
    
    optimizer_params: dict, optional, default: None. If optimizer_params is provided, then use the parameters specified in the optimizer_params to build the optimizer. Otherwise, the optimizer parameters in the self.params will be used to build the optimizer;
    
    resume: bool, optional, default: False, whether to resume training from an existing checkpoint;

    resume_lr: float, optional, default: None, the resume learning rate.
    
    Returns
    -------
    
    An optimizer for the given model.
    """
    from torch.optim import SGD, Adam, AdamW
    # from apex import optimizers
    type = optimizer_params.get('type', 'AdamW')
    params = optimizer_params.get('params', {})



    if resume:
        network_params = [{'params': model.parameters(), 'initial_lr': resume_lr}]
        params.update(lr = resume_lr)
    else:
        network_params = model.parameters()
    if type == 'SGD':
        optimizer = SGD(network_params, **params)
    elif type == 'AdamW':
        optimizer = AdamW(network_params, **params)
    else:
        raise NotImplementedError('Invalid optimizer type.')
    return optimizer


def get_lr_scheduler(optimizer, lr_scheduler_params = None, resume = False, resume_epoch = None):
    """
    Get the learning rate scheduler from configuration.
    
    Parameters
    ----------
    
    optimizer: an optimizer;
    
    lr_scheduler_params: dict, optional, default: None. If lr_scheduler_params is provided, then use the parameters specified in the lr_scheduler_params to build the learning rate scheduler. Otherwise, the learning rate scheduler parameters in the self.params will be used to build the learning rate scheduler;

    resume: bool, optional, default: False, whether to resume training from an existing checkpoint;

    resume_epoch: int, optional, default: None, the epoch of the checkpoint.
    
    Returns
    -------

    A learning rate scheduler for the given optimizer.
    """
    # type = lr_scheduler_params.get('type', '')
    # params = lr_scheduler_params.get('params', {})

    scheduler_args = dictToObj(lr_scheduler_params)
    # if resume:
    #     params.update(last_epoch = resume_epoch)
    from torch.optim.lr_scheduler import LambdaLR, ExponentialLR, LinearLR
    if scheduler_args.sched in ["cosine", "tanh", "step", "multistep", "plateau", "poly"]:
        scheduler, _ = create_scheduler(scheduler_args, optimizer)
    else:
        raise NotImplementedError('Invalid learning rate scheduler type.')

    return scheduler
