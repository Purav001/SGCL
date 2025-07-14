import torch
from torch import nn
from torch.nn import init
from torch.functional import F
from dotmap import DotMap
from sklearn import metrics


class ScorePredictor(nn.Module):
    def __init__(self, args, **params):
        super().__init__()
        self.args = DotMap(args.toDict())
        for k,v in params.items():
            self.args[k] = v
        
        if self.args.predictor == 'dot':
            pass
        elif self.args.predictor == '1-linear':
            self.predictor = nn.Linear(self.args.dim_embs*2, 1)
        elif self.args.predictor == '2-linear':
            self.predictor = nn.Sequential(nn.Linear(self.args.dim_embs*2, self.args.dim_embs),
                                          nn.LeakyReLU(),
                                          nn.Linear(self.args.dim_embs, 1))
        elif self.args.predictor == '3-linear':
            self.predictor = nn.Sequential(nn.Linear(self.args.dim_embs*2, self.args.dim_embs),
                                          nn.LeakyReLU(),
                                          nn.Linear(self.args.dim_embs, self.args.dim_embs),
                                          nn.LeakyReLU(),
                                          nn.Linear(self.args.dim_embs, 1)
                                         )
        elif self.args.predictor == '4-linear':
            self.predictor = nn.Sequential(nn.Linear(self.args.dim_embs*2, self.args.dim_embs),
                                          nn.LeakyReLU(),
                                          nn.Linear(self.args.dim_embs, self.args.dim_embs),
                                          nn.LeakyReLU(),
                                          nn.Linear(self.args.dim_embs, self.args.dim_embs),
                                          nn.LeakyReLU(),
                                          nn.Linear(self.args.dim_embs, 1)
                                         )
        self.reset_parameters()
            
    def reset_parameters(self):
        pass

    def forward(self, u_e, u_v):
        if self.args.predictor == 'dot':
            score = u_e.mul(u_v).sum(dim=-1)
        else:
            x = torch.cat([u_e, u_v], dim=-1)
            score = self.predictor(x).flatten()
        return score

def eval_model(embs, model, df, batched, args, device):
    if batched:
        dataset = LabelPairs(df)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.loss_batch_size, num_workers=args.num_workers, shuffle=True)
        y_pre_list = []
        y_true_list = []
        for pair, y in dataloader:
            uids, vids = pair.T
            score = model.predict_combine(embs, uids, vids, device)
            y_pre_list.append(torch.sigmoid(score))
            y_true_list.append(y)
        y_pre = torch.cat(y_pre_list, dim=-1).cpu().numpy()
        y_true = torch.cat(y_true_list, dim=-1).cpu().numpy()
    else:
        uids = torch.from_numpy(df.src.values).long()
        vids = torch.from_numpy(df.dst.values).long()
        score = model.predict_combine(embs, uids, vids, device)
        y_pre = torch.sigmoid(score).cpu().numpy()
        y_true = df['label'].values
    return y_true, y_pre
    
from sklearn import metrics

def eval_metric(embs, model, label_data, args, device):
    # Unpack embeddings from (embs, attn_weights) tuple if needed
    if isinstance(embs, tuple):
        embs = embs[0]

    u_feat = embs[label_data.src.values]
    v_feat = embs[label_data.dst.values]

    # Get prediction scores
    y_score = model.predict_combine((u_feat, v_feat, u_feat, v_feat), label_data.src.values, label_data.dst.values, device)
    y_pred = (y_score > 0.5).long().cpu().numpy()
    y_true = label_data['label'].values  # FIXED

    auc = metrics.roc_auc_score(y_true, y_score.cpu().numpy())
    prec = metrics.precision_score(y_true, y_pred)
    recl = metrics.recall_score(y_true, y_pred)
    micro_f1 = metrics.f1_score(y_true, y_pred, average='micro')
    binary_f1 = metrics.f1_score(y_true, y_pred, average='binary')
    macro_f1 = metrics.f1_score(y_true, y_pred, average='macro')
    acc = metrics.accuracy_score(y_true, y_pred)

    return auc, prec, recl, micro_f1, binary_f1, macro_f1, acc