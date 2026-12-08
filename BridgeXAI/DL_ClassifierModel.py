import numpy as np
import torch,os
from torch import nn as nn
from nnLayer import *
from metrics import *
from progress import pbar

class BaseClassifier:
    def __init__(self):
        pass
    def calculate_y_logit(self, X, XLen):
        pass
    def train(self, dataClass, batchSize=256, epoch=100, earlyStop=10, lr=0.001, savePath='model'):

        metrictor = Metrictor()
        mtc,bestMtc,stopSteps = 0.0,0.0,0
        # report=["ACC", "AUC", "Precision", "Recall", "F1", "LOSS", "Hit@k", "pP@k"]
        report=["ACC", "AUC", "Precision", "Recall", "F1", "LOSS"]
        main_metric="AUC"

        trainStream = dataClass.random_batch_data_stream(batchSize=batchSize, type='train', device=self.device)
        itersPerEpoch = (dataClass.trainSampleNum+batchSize-1)//batchSize

        optimizer = torch.optim.Adam(self.moduleList.parameters(), lr=lr, weight_decay=0.001)
        schedulerRLR = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=30, verbose=True)

        print('Start training: ', flush=True)
        # One results file per run. This used to be a fixed "results.txt" opened
        # in "w" mode, so every training run erased the previous run's record.
        self._results_path = f"{savePath}_results.txt" if savePath else "results.txt"
        with open(self._results_path, "w") as f:
            f.write(str(" "))

        for e in range(epoch):
            # Progress within the epoch: this loop is where training time goes,
            # so the bar shows movement rather than silence between epochs.
            for i in pbar(range(itersPerEpoch),
                          desc=f'epoch {e+1}/{epoch}', leave=False):
                self.to_train_mode()
                X,Y = next(trainStream)
                self._train_step(X,Y, optimizer)

            self.to_eval_mode()

            with open(getattr(self, "_results_path", "results.txt"), "a") as f:
                f.write(str(f'========== Epoch:{e+1:5d} ==========')+ "\n")
            print(f'========== Epoch:{e+1:5d} ==========')
            Y_pre,Y = self.calculate_y_prob_by_iterator(dataClass.one_epoch_batch_data_stream(batchSize, type='train', device=self.device))
            # train_protein_indices = dataClass.get_protein_indices('train')
            metrictor.set_data(Y_pre, Y)
            print(f'[Total Train]',end='')
            result = metrictor(report)
            with open(getattr(self, "_results_path", "results.txt"), "a") as f:
                f.write(str(result)+ "\n")
            print(f'[Total Valid]',end='')
            Y_pre,Y = self.calculate_y_prob_by_iterator(dataClass.one_epoch_batch_data_stream(batchSize, type='valid', device=self.device))
            # valid_protein_indices = dataClass.get_protein_indices('valid')
            metrictor.set_data(Y_pre, Y)
            res = metrictor(report)
            with open(getattr(self, "_results_path", "results.txt"), "a") as f:
                f.write(str(res)+ "\n")
            mtc = res[main_metric]
            schedulerRLR.step(mtc)
            print('=================================')


            if mtc>bestMtc:
                print(f'Bingo!!! Get a better Model with val {main_metric}: {mtc:.3f}!!!')
                with open(getattr(self, "_results_path", "results.txt"), "a") as f:
                    f.write(str(f'Bingo!!! Get a better Model with val {main_metric}: {mtc:.3f}!!!')+ "\n")
                bestMtc = mtc
                self.save("%s.pkl"%savePath, e+1, bestMtc, dataClass)
                stopSteps = 0
            else:
                stopSteps += 1
                if stopSteps>=earlyStop:
                    print(f'The val {main_metric} has not improved for more than {earlyStop} steps in epoch {e+1}, stop training.')
                    break

            with open(getattr(self, "_results_path", "results.txt"), "a") as f:
                f.write(str("=================================")+ "\n")

        self.predict(savePath, bestMtc, dataClass, batchSize, report)
    
    def predict(self, savePath, bestMtc, dataClass, batchSize, report):

        metrictor = Metrictor()
        self.load("%s.pkl"%savePath)
        self.to_eval_mode()
        os.rename("%s.pkl"%savePath, "%s_%s.pkl"%(savePath, ("%.3lf"%bestMtc)[2:]))

        print(f'============ Result ============')
        print(f'[Total Train]',end='')
        Y_pre,Y = self.calculate_y_prob_by_iterator(dataClass.one_epoch_batch_data_stream(batchSize, type='train', device=self.device))
        # train_protein_indices = dataClass.get_protein_indices('train')
        metrictor.set_data(Y_pre, Y)
        r1=metrictor(report)

        with open(getattr(self, "_results_path", "results.txt"), "a") as f:
            f.write(str("============ Result - Train ============")+ "\n")
            f.write(str(r1)+ "\n")

        print(f'[Total Valid]',end='')
        Y_pre,Y = self.calculate_y_prob_by_iterator(dataClass.one_epoch_batch_data_stream(batchSize, type='valid', device=self.device))
        # valid_protein_indices = dataClass.get_protein_indices('valid')
        metrictor.set_data(Y_pre, Y)
        res = metrictor(report)

        with open(getattr(self, "_results_path", "results.txt"), "a") as f:
            f.write(str("============ Result - Valid ============")+ "\n")
            f.write(str(res)+ "\n")

        if dataClass.testSampleNum>0:
            print(f'[Total Test]',end='')
            Y_pre,Y = self.calculate_y_prob_by_iterator(dataClass.one_epoch_batch_data_stream(batchSize, type='test', device=self.device))
            # test_protein_indices = dataClass.get_protein_indices('test')
            metrictor.set_data(Y_pre, Y)
            r2 = metrictor(report)

            with open(getattr(self, "_results_path", "results.txt"), "a") as f:
                f.write(str("============ Result - Test ============")+ "\n")
                f.write(str(r2)+ "\n")

        print(f'================================')

    def reset_parameters(self):
        for module in self.moduleList:
            for subModule in module.modules():
                if hasattr(subModule, "reset_parameters"):
                    subModule.reset_parameters()

    def save(self, path, epochs, bestMtc=None, dataClass=None):

        stateDict = {'epochs':epochs, 'bestMtc':bestMtc}

        for module in self.moduleList:
            stateDict[module.name] = module.state_dict()

        if dataClass is not None:
            if 'am2id' in stateDict: 
                stateDict['am2id'],stateDict['id2am'] = dataClass.am2id,dataClass.id2am
            if 'go2id' in stateDict:
                stateDict['go2id'],stateDict['id2go'] = dataClass.go2id,dataClass.id2go
            if 'at2id' in stateDict:
                stateDict['at2id'],stateDict['id2at'] = dataClass.at2id,dataClass.id2at

        torch.save(stateDict, path)
        print('Model saved in "%s".'%path)

    def load(self, path, map_location=None, dataClass=None):
        parameters = torch.load(path, map_location=map_location, weights_only=False)
        for module in self.moduleList:
            module.load_state_dict(parameters[module.name])
        if dataClass is not None:
            if 'am2id' in parameters:
                dataClass.am2id,dataClass.id2am = parameters['am2id'],parameters['id2am']
            if 'go2id' in parameters:
                dataClass.go2id,dataClass.id2go = parameters['go2id'],parameters['id2go']
            if 'at2id' in parameters:
                dataClass.at2id,dataClass.id2at = parameters['at2id'],parameters['id2at']
        print("%d epochs and %.3lf val Score 's model load finished."%(parameters['epochs'], parameters['bestMtc']))

    def calculate_y_prob(self, X):
        Y_pre = self.calculate_y_logit(X)['y_logit']
        return torch.sigmoid(Y_pre)

    def calculate_loss(self, X, Y):
        out = self.calculate_y_logit(X)
        Y_logit = out['y_logit']
        
        addLoss = 0.0
        if 'loss' in out: addLoss += out['loss']
        return self.criterion(Y_logit, Y) + addLoss
    
    def calculate_y_prob_by_iterator(self, dataStream):
        YArr,Y_preArr = [],[]
        while True:
            try:
                X,Y = next(dataStream)
            except:
                break
            Y_pre,Y = self.calculate_y_prob(X).cpu().data.numpy(),Y.cpu().data.numpy()
            YArr.append(Y)
            Y_preArr.append(Y_pre)
        YArr,Y_preArr = np.hstack(YArr).astype('int32'),np.hstack(Y_preArr).astype('float32')
        return Y_preArr, YArr

    def to_train_mode(self):
        for module in self.moduleList:
            module.train()

    def to_eval_mode(self):
        for module in self.moduleList:
            module.eval()

    def _train_step(self, X, Y, optimizer):

        loss = self.calculate_loss(X, Y)
        loss.backward()

        nn.utils.clip_grad_norm_(self.moduleList.parameters(), max_norm=20, norm_type=2)
        optimizer.step()
        optimizer.zero_grad()

        return loss

class DTI_Bridge(BaseClassifier):
    def __init__(self, outSize, 
                 cHiddenSizeList, 
                 fHiddenSizeList, 
                 fSize=1024, cSize=8422,
                 gcnHiddenSizeList=[], fcHiddenSizeList=[], nodeNum=32, resnet=True,
                 hdnDropout=0.1, fcDropout=0.2, device=torch.device('cuda'),
                 useFeatures = {"kmers":True,"pSeq":True,"FP":True,"dSeq":True},
                 fusion='cat'):
        # fusion='mul' -> original BridgeDPI (element-wise product of the two GCN outputs)
        # fusion='cat' -> modified variant used for modality-wise attribution
        assert fusion in ('cat', 'mul'), "fusion must be 'cat' or 'mul'"
        self.fusion = fusion

        self.nodeEmbedding = TextEmbedding(torch.tensor(np.random.normal(size=(max(nodeNum,0),outSize)), dtype=torch.float32), dropout=hdnDropout, name='nodeEmbedding').to(device)
        self.amEmbedding = TextEmbedding(torch.eye(24), dropout=hdnDropout, freeze=True, name='amEmbedding').to(device)

        self.pCNN = TextCNN(24, 64, [25], ln=True, name='pCNN').to(device)
        self.pFcLinear = MLP(64, outSize, dropout=hdnDropout, bnEveryLayer=True, dpEveryLayer=True, outBn=True, outAct=True, outDp=True, name='pFcLinear').to(device)

        self.dCNN = TextCNN(75, 64, [7], ln=True, name='dCNN').to(device)
        self.dFcLinear = MLP(64, outSize, dropout=hdnDropout, bnEveryLayer=True, dpEveryLayer=True, outBn=True, outAct=True, outDp=True, name='dFcLinear').to(device)

        self.fFcLinear = MLP(fSize, outSize, fHiddenSizeList, outAct=True, name='fFcLinear', dropout=hdnDropout, dpEveryLayer=True, outDp=True, bnEveryLayer=True, outBn=True).to(device)
        self.cFcLinear = MLP(cSize, outSize, cHiddenSizeList, outAct=True, name='cFcLinear', dropout=hdnDropout, dpEveryLayer=True, outDp=True, bnEveryLayer=True, outBn=True).to(device)
        
        self.nodeGCN = GCN(outSize, outSize, gcnHiddenSizeList, name='nodeGCN', dropout=hdnDropout, dpEveryLayer=True, outDp=True, bnEveryLayer=True, outBn=True, resnet=resnet).to(device)
        
        # 'cat' always doubles the decoder input, with or without bridge nodes, so that
        # cat_n0 is a genuine concatenation baseline and not a copy of mul_n0.
        decoderInSize = outSize*2 if fusion == 'cat' else outSize
        self.fcLinear = MLP(decoderInSize, 1, fcHiddenSizeList, dropout=fcDropout, bnEveryLayer=True, dpEveryLayer=True).to(device)

        self.criterion = nn.BCEWithLogitsLoss()

        self.moduleList = nn.ModuleList([self.nodeEmbedding,self.cFcLinear,self.fFcLinear,self.nodeGCN,self.fcLinear, 
                                         self.amEmbedding, self.pCNN, self.pFcLinear, self.dCNN, self.dFcLinear])
        self.device = device
        self.resnet = resnet
        self.nodeNum = nodeNum
        self.hdnDropout = hdnDropout
        self.useFeatures = useFeatures

    def calculate_y_logit(self, X):

        # print(X['aminoCtr'].shape)  
        # print(X['aminoCtr'])
        # print(X['aminoSeq'].shape)  
        # print(X['aminoSeq'])
        
        # # Check for special tokens
        # amino_seq = X['aminoSeq']
        # print(f"Unique token IDs in aminoSeq: {torch.unique(amino_seq)}")
        # print(f"Number of <UNK> tokens (ID 0): {(amino_seq == 0).sum().item()}")
        # print(f"Number of <EOS> tokens (ID 1): {(amino_seq == 1).sum().item()}")
        # print(f"Number of other tokens (IDs 2-22): {((amino_seq >= 2) & (amino_seq <= 22)).sum().item()}")
        # print(f"Any tokens >= 23: {(amino_seq >= 23).sum().item()}")
        
        # print(self.amEmbedding(X['aminoSeq']).shape)  
        # print(self.amEmbedding(X['aminoSeq']))
        # print(self.pCNN(self.amEmbedding(X['aminoSeq'])).shape)  
        # print(self.pCNN(self.amEmbedding(X['aminoSeq'])))

        # print(X['atomFin'].shape)
        # print(X['atomFin'])
        # print(X['atomFea'].shape)
        # print(X['atomFea'])
        # print(self.dCNN(X['atomFea']).shape)
        # print(self.dCNN(X['atomFea']))
        # exit()
        Xam = (self.cFcLinear(X['aminoCtr']).unsqueeze(1) if self.useFeatures['kmers'] else 0) + \
              (self.pFcLinear(self.pCNN(self.amEmbedding(X['aminoSeq']))).unsqueeze(1) if self.useFeatures['pSeq'] else 0) # => batchSize × 1 × outSize

        Xat = (self.fFcLinear(X['atomFin']).unsqueeze(1) if self.useFeatures['FP'] else 0) + \
              (self.dFcLinear(self.dCNN(X['atomFea'])).unsqueeze(1) if self.useFeatures['dSeq'] else 0) # => batchSize × 1 × outSize

        if self.nodeNum>0:
            node = self.nodeEmbedding.dropout2(self.nodeEmbedding.dropout1(self.nodeEmbedding.embedding.weight)).repeat(len(Xat), 1, 1)
            node = torch.cat([Xam, Xat, node], dim=1) # => batchSize × nodeNum × outSize
            
            nodeDist = torch.sqrt(torch.sum(node**2,dim=2,keepdim=True)+1e-8)# => batchSize × nodeNum × 1 
            cosNode = torch.matmul(node,node.transpose(1,2)) / (nodeDist*nodeDist.transpose(1,2)+1e-8) # => batchSize × nodeNum × nodeNum
            cosNode[cosNode<0] = 0 # only positive cos interactions
            # For diagonal setting to 1
            cosNode[:,range(node.shape[1]),range(node.shape[1])] = 1 # => batchSize × nodeNum × nodeNum
            
            D = torch.eye(node.shape[1], dtype=torch.float32, device=self.device).repeat(len(Xam),1,1) # => batchSize × nodeNum × nodeNum
            D[:,range(node.shape[1]),range(node.shape[1])] = 1/(torch.sum(cosNode,dim=2)**0.5)
            pL = torch.matmul(torch.matmul(D,cosNode),D) # => batchSize × batchnodeNum × nodeNumSize

            node_gcned = self.nodeGCN(node, pL) # => batchSize × nodeNum × outSize
            if self.fusion == 'mul':
                node_embed = node_gcned[:,0,:]*node_gcned[:,1,:] # original BridgeDPI => batchSize × outSize
            else:
                node_embed = torch.cat([node_gcned[:,0,:], node_gcned[:,1,:]], dim=1) # => batchSize × (outSize * 2)
        else:
            if self.fusion == 'mul':
                node_embed = (Xam*Xat).squeeze(dim=1) # original BridgeDPI w/o bridge => batchSize × outSize
            else:
                node_embed = torch.cat([Xam, Xat], dim=2).squeeze(dim=1) # => batchSize × (outSize * 2)

        return {"y_logit":self.fcLinear(node_embed).squeeze(dim=1)}#, "loss":1*l2}

