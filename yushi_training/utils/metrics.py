if __name__ == "__main__":
    import sys
    sys.path.append('/mnt/cache/gongjunchao/workdir/radar_forecasting')
import torch
import numpy as np
from typing import  Optional, Sequence
from torchmetrics import Metric
from utils.misc import is_dist_avail_and_initialized
import torch.distributed as dist
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
import einops
import torch.nn.functional as F
from einops import rearrange
import scipy
from torchvision.transforms.functional import center_crop






def _threshold(target, pred ,T):
    t = (target >= T).float()
    p = (pred >= T).float()
    is_nan = torch.logical_or(torch.isnan(target),
                              torch.isnan(pred))
    t[is_nan] = 0
    p[is_nan] = 0
    return t, p



class SEVIRSkillScore(object):
    def __init__(self,
                 layout='NHWT',
                 mode='0',
                 seq_len=None,
                 preprocess_type='sevir',
                 threshold_list=[16, 74, 133, 160, 181, 219],
                 metrics_list=['csi', 'csi-4-avg', 'csi-16-avg',
                               'csi-4-max', 'csi-16-max', 'bias',
                               'csi-interval-1', 'csi-interval-2', 'csi-interval-3', 'csi-interval-4',
                                'sucr', 'pod', 'hss'], #['csi', 'bias', 'sucr', 'pod'],
                 dist_eval=False,
                 pred_interval=4,
                 eps=1e-4,):
        self.layout = layout
        self.preprocess_type = preprocess_type
        self.threshold_list = threshold_list
        self.metrics_list = metrics_list
        self.eps = eps
        self.mode = mode
        self.seq_len = seq_len
        self.pred_interval = pred_interval
   
        self.dist_eval = dist_eval
        # self.device = device
        
        if mode in ("0", ):
            self.keep_seq_len_dim = False
            state_shape = (len(self.threshold_list), )
        elif mode in ("1", "2"):
            self.keep_seq_len_dim = True
            assert isinstance(self.seq_len, int), "seq_len must be provided when we need to keep seq_len dim."
            state_shape = (len(self.threshold_list), self.seq_len)
        else:
            raise NotImplementedError(f"mode {mode} not supported!")
        
        self.hits = torch.zeros(state_shape)
        self.misses = torch.zeros(state_shape)
        self.fas = torch.zeros(state_shape)
        self.cor = torch.zeros(state_shape)

        ## pooling csi ##
        self.hits_avg_pool_4 = torch.zeros(state_shape)
        self.misses_avg_pool_4 = torch.zeros(state_shape)
        self.fas_avg_pool_4 = torch.zeros(state_shape)

        self.hits_max_pool_4 = torch.zeros(state_shape)
        self.misses_max_pool_4 = torch.zeros(state_shape)
        self.fas_max_pool_4 = torch.zeros(state_shape)

        self.hits_avg_pool_16 = torch.zeros(state_shape)
        self.misses_avg_pool_16 = torch.zeros(state_shape)
        self.fas_avg_pool_16 = torch.zeros(state_shape)

        self.hits_max_pool_16 = torch.zeros(state_shape)
        self.misses_max_pool_16 = torch.zeros(state_shape)
        self.fas_max_pool_16 = torch.zeros(state_shape)

        #different intervals
        self.hits_interval_1 = torch.zeros(state_shape)
        self.misses_interval_1 = torch.zeros(state_shape)
        self.fas_interval_1 = torch.zeros(state_shape)
        self.cor_interval_1 = torch.zeros(state_shape)

        self.hits_interval_2 = torch.zeros(state_shape)
        self.misses_interval_2 = torch.zeros(state_shape)
        self.fas_interval_2 = torch.zeros(state_shape)
        self.cor_interval_2 = torch.zeros(state_shape)

        self.hits_interval_3 = torch.zeros(state_shape)
        self.misses_interval_3 = torch.zeros(state_shape)
        self.fas_interval_3 = torch.zeros(state_shape)
        self.cor_interval_3 = torch.zeros(state_shape)

        self.hits_interval_4 = torch.zeros(state_shape)
        self.misses_interval_4 = torch.zeros(state_shape)
        self.fas_interval_4 = torch.zeros(state_shape)
        self.cor_interval_4 = torch.zeros(state_shape)

    def pod(self, hits, misses, fas, eps):
        return hits / (hits + misses + eps)

    def sucr(self, hits, misses, fas, eps):
        return hits / (hits + fas + eps)

    def csi(self, hits, misses, fas, eps):
        return hits / (hits + misses + fas + eps)

    def bias(self, hits, misses, fas, eps):
        bias = (hits + fas) / (hits + misses + eps)
        logbias = torch.pow(bias / torch.log(torch.tensor(2.0)), 2.0)
        return logbias
    
    def hss(self, hits, misses, fas, cor, eps):
        hss = 2 * (hits * cor - misses * fas) / ((hits + misses) * (misses + cor) + (hits + fas) * (fas + cor) + eps)
        return hss


    def synchronize_between_processes(self):
        if not is_dist_avail_and_initialized():
            return
        dist.barrier()
        dist.all_reduce(self.hits)
        dist.all_reduce(self.misses)
        dist.all_reduce(self.fas)
        ### avg 4 ###
        dist.all_reduce(self.hits_avg_pool_4)
        dist.all_reduce(self.misses_avg_pool_4)
        dist.all_reduce(self.fas_avg_pool_4)
        ### max 4 ###
        dist.all_reduce(self.hits_max_pool_4)
        dist.all_reduce(self.misses_max_pool_4)
        dist.all_reduce(self.fas_max_pool_4)
        ### avg 16 ###
        dist.all_reduce(self.hits_avg_pool_16)
        dist.all_reduce(self.misses_avg_pool_16)
        dist.all_reduce(self.fas_avg_pool_16)
        ### max 16 ###
        dist.all_reduce(self.hits_max_pool_16)
        dist.all_reduce(self.misses_max_pool_16)
        dist.all_reduce(self.fas_max_pool_16)
        ###  interval_1  ###
        dist.all_reduce(self.hits_interval_1)
        dist.all_reduce(self.misses_interval_1)
        dist.all_reduce(self.fas_interval_1)
        ###  interval_2  ###
        dist.all_reduce(self.hits_interval_2)
        dist.all_reduce(self.misses_interval_2)
        dist.all_reduce(self.fas_interval_2)
        ###  interval_3  ###
        dist.all_reduce(self.hits_interval_3)
        dist.all_reduce(self.misses_interval_3)
        dist.all_reduce(self.fas_interval_3)
        ###  interval_4  ###
        dist.all_reduce(self.hits_interval_4)
        dist.all_reduce(self.misses_interval_4)
        dist.all_reduce(self.fas_interval_4)

    @property
    def hits_misses_fas_reduce_dims(self):
        if not hasattr(self, "_hits_misses_fas_reduce_dims"):
            seq_dim = self.layout.find('T')
            self._hits_misses_fas_reduce_dims = list(range(len(self.layout)))
            if self.keep_seq_len_dim:
                self._hits_misses_fas_reduce_dims.pop(seq_dim)
        return self._hits_misses_fas_reduce_dims

    def preprocess(self, pred, target):
        if self.preprocess_type == "sevir":
            pred = pred.detach() / (1. / 255.)
            target = target.detach() / (1. / 255.)
        elif self.preprocess_type == 'shanghai_multilayer':
            pred = pred.detach() / (1. / 70.)
            target = target.detach() / (1. / 70.)
        else:
            raise NotImplementedError
        return pred, target

    def preprocess_pool(self, pred, target, pool_size=4, type='avg'):
        if self.preprocess_type == "sevir":
            pred = pred.detach() / (1. / 255.)
            target = target.detach() / (1. / 255.)
        elif self.preprocess_type == 'shanghai_multilayer':
            pred = pred.detach() / (1. / 70.)
            target = target.detach() / (1. / 70.)
        b, t, _, _, _ = pred.shape
        pred = rearrange(pred, 'b t c h w -> (b t) c h w')
        target = rearrange(target, 'b t c h w -> (b t) c h w')
        if type == 'avg':
            pred = F.avg_pool2d(pred, kernel_size=pool_size, stride=pool_size)
            target = F.avg_pool2d(target, kernel_size=pool_size, stride=pool_size)
        elif type == 'max':
            pred = F.max_pool2d(pred, kernel_size=pool_size, stride=pool_size)
            target = F.max_pool2d(target, kernel_size=pool_size, stride=pool_size)
        pred = rearrange(pred, '(b t) c h w -> b t c h w', b=b)
        target = rearrange(target, '(b t) c h w -> b t c h w', b=b)
        return pred, target


    def calc_seq_hits_misses_fas(self, pred, target, threshold):
        with torch.no_grad():
            t, p = _threshold(target, pred, threshold)
            hits = torch.sum(t * p, dim=self.hits_misses_fas_reduce_dims).int()
            misses = torch.sum(t * (1 - p), dim=self.hits_misses_fas_reduce_dims).int()
            fas = torch.sum((1 - t) * p, dim=self.hits_misses_fas_reduce_dims).int()
            cor = torch.sum((1 - t) * (1 - p), dim=self.hits_misses_fas_reduce_dims).int()
        return hits, misses, fas, cor
    
    @torch.no_grad()
    def update(self, pred, target):
        if self.preprocess_type == 'shanghai_multilayer':
            pred = pred[:, :, 0, ...].unsqueeze(dim=2)
            target = target[:, :, 0, ...].unsqueeze(dim=2)
        ## pool 1 ##
        self.hits = self.hits.to(pred.device)
        self.misses = self.misses.to(pred.device)
        self.fas = self.fas.to(pred.device)
        self.cor = self.cor.to(pred.device)
        _pred, _target = self.preprocess(pred, target)
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits[i] += hits
            self.misses[i] += misses
            self.fas[i] += fas
            self.cor[i] += cor
        ## max pool 4 ##
        self.hits_max_pool_4 = self.hits_max_pool_4.to(pred.device)
        self.misses_max_pool_4 = self.misses_max_pool_4.to(pred.device)
        self.fas_max_pool_4 = self.fas_max_pool_4.to(pred.device)
        _pred, _target = self.preprocess_pool(pred, target, pool_size=4, type='max')
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_max_pool_4[i] += hits
            self.misses_max_pool_4[i] += misses
            self.fas_max_pool_4[i] += fas 
        ## max pool 16 ##
        self.hits_max_pool_16 = self.hits_max_pool_16.to(pred.device)
        self.misses_max_pool_16 = self.misses_max_pool_16.to(pred.device)
        self.fas_max_pool_16 = self.fas_max_pool_16.to(pred.device)
        _pred, _target = self.preprocess_pool(pred, target, pool_size=16, type='max')
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_max_pool_16[i] += hits
            self.misses_max_pool_16[i] += misses
            self.fas_max_pool_16[i] += fas 
        ## avg pool 4 ##
        self.hits_avg_pool_4 = self.hits_avg_pool_4.to(pred.device)
        self.misses_avg_pool_4 = self.misses_avg_pool_4.to(pred.device)
        self.fas_avg_pool_4 = self.fas_avg_pool_4.to(pred.device)
        _pred, _target = self.preprocess_pool(pred, target, pool_size=4, type='avg')
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_avg_pool_4[i] += hits
            self.misses_avg_pool_4[i] += misses
            self.fas_avg_pool_4[i] += fas 
        ## avg pool 16 ##
        self.hits_avg_pool_16 = self.hits_avg_pool_16.to(pred.device)
        self.misses_avg_pool_16 = self.misses_avg_pool_16.to(pred.device)
        self.fas_avg_pool_16 = self.fas_avg_pool_16.to(pred.device)
        _pred, _target = self.preprocess_pool(pred, target, pool_size=16, type='avg')
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_avg_pool_16[i] += hits
            self.misses_avg_pool_16[i] += misses
            self.fas_avg_pool_16[i] += fas 
        
        length = pred.shape[1]
        interval = self.pred_interval
        interval_indexs = np.linspace(0, length-1, interval, dtype=int)

        ## interval 1 ##
        self.hits_interval_1 = self.hits_interval_1.to(pred.device)
        self.misses_interval_1 = self.misses_interval_1.to(pred.device)
        self.fas_interval_1 = self.fas_interval_1.to(pred.device)
        self.cor_interval_1 = self.cor_interval_1.to(pred.device)
        _pred, _target = self.preprocess(pred[:, interval_indexs[0]:interval_indexs[0]+1], 
                                         target[:, interval_indexs[0]:interval_indexs[0]+1])
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_interval_1[i] += hits
            self.misses_interval_1[i] += misses
            self.fas_interval_1[i] += fas
            self.cor_interval_1[i] += cor

        ## interval 2 ##
        self.hits_interval_2 = self.hits_interval_2.to(pred.device)
        self.misses_interval_2 = self.misses_interval_2.to(pred.device)
        self.fas_interval_2 = self.fas_interval_2.to(pred.device)
        self.cor_interval_2 = self.cor_interval_2.to(pred.device)
        _pred, _target = self.preprocess(pred[:, interval_indexs[1]:interval_indexs[1]+1], 
                                         target[:, interval_indexs[1]:interval_indexs[1]+1])
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_interval_2[i] += hits
            self.misses_interval_2[i] += misses
            self.fas_interval_2[i] += fas
            self.cor_interval_2[i] += cor

        ## interval 3 ##
        self.hits_interval_3 = self.hits_interval_3.to(pred.device)
        self.misses_interval_3 = self.misses_interval_3.to(pred.device)
        self.fas_interval_3 = self.fas_interval_3.to(pred.device)
        self.cor_interval_3 = self.cor_interval_3.to(pred.device)
        _pred, _target = self.preprocess(pred[:, interval_indexs[2]:interval_indexs[2]+1], 
                                         target[:, interval_indexs[2]:interval_indexs[2]+1])
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_interval_3[i] += hits
            self.misses_interval_3[i] += misses
            self.fas_interval_3[i] += fas
            self.cor_interval_3[i] += cor

        ## interval 4 ##
        self.hits_interval_4 = self.hits_interval_4.to(pred.device)
        self.misses_interval_4 = self.misses_interval_4.to(pred.device)
        self.fas_interval_4 = self.fas_interval_4.to(pred.device)
        self.cor_interval_4 = self.cor_interval_4.to(pred.device)
        _pred, _target = self.preprocess(pred[:, interval_indexs[3]:interval_indexs[3]+1], 
                                         target[:, interval_indexs[3]:interval_indexs[3]+1])
        for i, threshold in enumerate(self.threshold_list):
            hits, misses, fas, cor = self.calc_seq_hits_misses_fas(_pred, _target, threshold)
            self.hits_interval_4[i] += hits
            self.misses_interval_4[i] += misses
            self.fas_interval_4[i] += fas
            self.cor_interval_4[i] += cor

    def _get_hits_misses_fas(self, metric_name):
        if metric_name.endswith('-4-avg'):
            hits = self.hits_avg_pool_4
            misses = self.misses_avg_pool_4
            fas = self.fas_avg_pool_4
        elif metric_name.endswith('-16-avg'):
            hits = self.hits_avg_pool_16
            misses = self.misses_avg_pool_16
            fas = self.fas_avg_pool_16
        elif metric_name.endswith('-4-max'):
            hits = self.hits_max_pool_4
            misses = self.misses_max_pool_4
            fas = self.fas_max_pool_4
        elif metric_name.endswith('-16-max'):
            hits = self.hits_max_pool_16
            misses = self.misses_max_pool_16
            fas = self.fas_max_pool_16
        elif metric_name.endswith('-interval-1'):
            hits = self.hits_interval_1
            misses = self.misses_interval_1
            fas = self.fas_interval_1
        elif metric_name.endswith('-interval-2'):
            hits = self.hits_interval_2
            misses = self.misses_interval_2
            fas = self.fas_interval_2
        elif metric_name.endswith('-interval-3'):
            hits = self.hits_interval_3
            misses = self.misses_interval_3
            fas = self.fas_interval_3
        elif metric_name.endswith('-interval-4'):
            hits = self.hits_interval_4
            misses = self.misses_interval_4
            fas = self.fas_interval_4
        else:
            hits = self.hits
            misses = self.misses
            fas = self.fas
        return [hits, misses, fas]
    
    def _get_correct_negtives(self):
        return self.cor
    
    @torch.no_grad()
    def compute(self):
        if self.dist_eval:
            self.synchronize_between_processes()
        
        metrics_dict = {'pod': self.pod,
                        'csi': self.csi,
                        'csi-4-avg': self.csi, 
                        'csi-16-avg': self.csi,
                        'csi-4-max': self.csi, 
                        'csi-16-max': self.csi,
                        'csi-interval-1': self.csi,
                        'csi-interval-2': self.csi,
                        'csi-interval-3': self.csi,
                        'csi-interval-4': self.csi,
                        'sucr': self.sucr,
                        'bias': self.bias,
                        'hss': self.hss}
        ret = {}
        for threshold in self.threshold_list:
            ret[threshold] = {}
        ret["avg"] = {}
        
        for metrics in self.metrics_list:
            if self.keep_seq_len_dim:
                score_avg = np.zeros((self.seq_len, ))
            else:
                score_avg = 0
            hits, misses, fas = self._get_hits_misses_fas(metrics)
            # scores = metrics_dict[metrics](self.hits, self.misses, self.fas, self.eps)
            if metrics != 'hss':
                scores = metrics_dict[metrics](hits, misses, fas, self.eps)
            else:
                cor = self._get_correct_negtives()
                scores = metrics_dict[metrics](hits, misses, fas, cor, self.eps)
            scores = scores.detach().cpu().numpy()
            for i, threshold in enumerate(self.threshold_list):
                if self.keep_seq_len_dim:
                    score = scores[i]  # shape = (seq_len, )
                else:
                    score = scores[i].item()  # shape = (1, )
                if self.mode in ("0", "1"):
                    ret[threshold][metrics] = score
                elif self.mode in ("2", ):
                    ret[threshold][metrics] = np.mean(score).item()
                else:
                    raise NotImplementedError
                score_avg += score
            score_avg /= len(self.threshold_list)
            if self.mode in ("0", "1"):
                ret["avg"][metrics] = score_avg
            elif self.mode in ("2",):
                ret["avg"][metrics] = np.mean(score_avg).item()
            else:
                raise NotImplementedError
        return ret


    def reset(self):
        self.hits = self.hits*0
        self.misses = self.misses*0
        self.fas = self.fas*0

        self.hits_avg_pool_4 *= 0
        self.hits_avg_pool_16 *= 0
        self.hits_max_pool_4 *= 0
        self.hits_max_pool_16 *= 0
        self.hits_interval_1 *= 0
        self.hits_interval_2 *= 0
        self.hits_interval_3 *= 0
        self.hits_interval_4 *= 0

        self.misses_avg_pool_4 *= 0
        self.misses_avg_pool_16 *= 0
        self.misses_max_pool_4 *= 0
        self.misses_max_pool_16 *= 0
        self.misses_interval_1 *= 0
        self.misses_interval_2 *= 0
        self.misses_interval_3 *= 0
        self.misses_interval_4 *= 0
 
        self.fas_avg_pool_4 *= 0
        self.fas_avg_pool_16 *= 0
        self.fas_max_pool_4  *= 0
        self.fas_max_pool_16  *= 0
        self.fas_interval_1  *= 0
        self.fas_interval_2  *= 0
        self.fas_interval_3  *= 0
        self.fas_interval_4  *= 0



    

    