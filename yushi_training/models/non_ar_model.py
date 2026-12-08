import torch
from models.model import basemodel
import torch.cuda.amp as amp
from torch.functional import F
from torch.distributions import Normal
import time
import copy
from megatron_utils import mpu
import numpy as np

import utils.misc as utils
import math
import wandb

### paralle ensemble ###
from megatron_utils.parallel_state import get_ensemble_parallel_group

class non_ar_model(basemodel):
    def __init__(self, logger, **params) -> None:
        super().__init__(logger, **params)
        self.logger_print_time = False
        self.data_begin_time = time.time()
        self.rss_training = params.get('rss_training', False)
    def data_preprocess(self, data):
        data_dict = {}
        inp_data = data['inputs'].float().to(self.device, non_blocking=True, dtype=self.data_type)
        tar_data = data['data_samples'].float().to(self.device, non_blocking=True, dtype=self.data_type)

        data_dict.update({'inputs': inp_data, 'data_samples': tar_data})
        return data_dict


    def train_one_step(self, batch_data, step):
        data_dict = self.data_preprocess(batch_data)
        inp, tar = data_dict['inputs'], data_dict['data_samples']
        self.optimizer[list(self.model.keys())[0]].zero_grad()
        prediction = self.model[list(self.model.keys())[0]](inp)
        loss = self.loss(prediction, tar)
        loss.backward()
        self.optimizer[list(self.model.keys())[0]].step()

        
        if self.visualizer_type is None:
            pass
        elif self.visualizer_type == 'sevir_visualizer' and (step) % self.visualizer_step==0:
            pass
        else:
            pass
        return {self.loss_type: loss.item()}
    


    def test_one_step(self, batch_data):
        data_dict = self.data_preprocess(batch_data)
        inp, tar = data_dict['inputs'], data_dict['data_samples']
        with torch.no_grad():
            prediction = self.model[list(self.model.keys())[0]](inp)
        loss_records = {}
        ## evaluate other metrics ##
        data_dict = {}
        data_dict['gt'] = tar
        data_dict['pred'] = prediction
        MSE_loss = torch.mean((prediction - tar) ** 2).item()
        loss = self.loss(prediction, tar)

        ## evaluation ##
        if self.metrics_type == 'SEVIRSkillScore':
            data_dict['gt'] = data_dict['gt']
            data_dict['pred'] = data_dict['pred']
            self.eval_metrics.update(target=data_dict['gt'], pred=data_dict['pred'])
            loss_records.update({self.loss_type: loss.item()})
            loss_records.update({'MSE': MSE_loss})
        else: 
            raise not NotImplementedError

                
        return loss_records
    
    @torch.no_grad()
    def test(self, test_data_loader, epoch):
        metric_logger = utils.MetricLogger(delimiter="  ", sync=True)
        # set model to eval
        for key in self.model:
            self.model[key].eval()
        data_loader = test_data_loader

        for step, batch in enumerate(data_loader):
            if self.debug and step>= 2:
                break
            loss = self.test_one_step(batch)
            metric_logger.update(**loss)

        ## compute metrics ##
        losses = {}
        metrics = self.eval_metrics.compute()
        for thr, thr_dict in metrics.items():
            for k, v in thr_dict.items():
                losses.update({f'{thr}-{k}': v})
        self.eval_metrics.reset()
        metric_logger.update(**losses)
        self.logger.info('  '.join(
                [f'Epoch [{epoch + 1}](val stats)',
                 "{meters}"]).format(
                    meters=str(metric_logger)
                 ))
        
        
        global_val_loss = metric_logger.meters[self.loss_type].global_avg
        global_avg_csi = metric_logger.meters['avg-csi'].global_avg


        return metric_logger
    



