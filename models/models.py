import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from functools import partial
from validators import url
import numpy as np
from torch import nn
import numpy as np
import types
import torch
from models.vit import SimpleViT

zoo_params = {
    'simple_vit': {
        'fc_name': 'linear_head',
        'init_op': SimpleViT
    },
}

def get_net(model_name, num_classes=2, in_chans=3, pretrained=True, ckpt_path=None, strict_loading=False, emb_size=512):
    net = zoo_params[model_name]['init_op'](num_classes=num_classes, in_chans=in_chans, pretrained=pretrained, dim=emb_size)
    net.model_name = model_name

    if ckpt_path is not None:
        if url(ckpt_path):
            state_dict = torch.hub.load_state_dict_from_url(ckpt_path)['state_dict']
        else:
            state_dict = torch.load(ckpt_path, map_location='cpu')['state_dict']
        state_dict = {k[4:]: v for k, v in state_dict.items()}

        # Check FC compatibility
        #if state_dict[zoo_params[model_name]['fc_name']]:
        #    out_fc, _ = state_dict[zoo_params[model_name]['fc_name'] + '.weight'].shape
        #    if out_fc != num_classes:
        #        del state_dict[zoo_params[model_name]['fc_name'] + '.weight']
        #        del state_dict[zoo_params[model_name]['fc_name'] + '.bias']

        net.load_state_dict(state_dict, strict=strict_loading)

        # clean up
        del state_dict
    return net
